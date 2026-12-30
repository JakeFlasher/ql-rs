use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_credit::{
    HawkesCalibrationConfig, HawkesCalibrationQuote, HawkesCdoTrancheSpec, HawkesComplex,
    HawkesConstituentThinningSpec, HawkesContagionError, HawkesContagionParams,
    HawkesContagionWwrCvaSpec, HawkesDiscountCurve, HawkesFourierConfig, HawkesInversionMethod,
    HawkesJumpDistribution, HawkesKthToDefaultSpec, HawkesMcConfig, HawkesRiccatiConfig,
    PiecewiseBaselineIntensity, ProtectionSide, calibrate_hawkes_contagion_tranches,
    hawkes_analytical_moments, hawkes_default_count_pmf, hawkes_expected_capped_portfolio_loss,
    hawkes_expected_tranche_losses_batch, hawkes_joint_laplace_transform, price_hawkes_cdo_tranche,
    price_hawkes_contagion_wwr_cva, price_hawkes_kth_to_default, simulate_hawkes_contagion_mc,
    thin_hawkes_to_constituents,
};
use ql_math::PhiloxRng;

fn quarterly_schedule(years: usize) -> Vec<f64> {
    (1..=(years * 4)).map(|i| i as f64 * 0.25).collect()
}

/// Regularized lower incomplete gamma P(n, x) = 1 - exp(-x) sum_{k=0}^{n-1} x^k / k! for integer n >= 1.
fn lower_inc_gamma_int(n: usize, x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..n {
        term *= x / k as f64;
        sum += term;
    }
    (1.0 - (-x).exp() * sum).clamp(0.0, 1.0)
}

/// Exact analytical Compound Poisson(Lambda) + Gamma(shape_k, beta) put expectation E[(K - L)_+]
/// for integer shape_k >= 1 (shape_k = 1 is Exponential(mean = beta)).
fn exact_compound_poisson_gamma_put(
    lambda_tot: f64,
    shape_k: usize,
    beta: f64,
    strike: f64,
) -> f64 {
    if strike <= 0.0 {
        return 0.0;
    }
    let mut p_n = (-lambda_tot).exp();
    let mut total = p_n * strike; // n = 0 atom
    let x = strike / beta;
    for n in 1..=200 {
        p_n *= lambda_tot / n as f64;
        if p_n < 1e-18 && n as f64 > lambda_tot + 30.0 {
            break;
        }
        let a = n * shape_k;
        let e_put_n =
            strike * lower_inc_gamma_int(a, x) - (a as f64 * beta) * lower_inc_gamma_int(a + 1, x);
        total += p_n * e_put_n;
    }
    total
}

fn exact_compound_poisson_fixed_el(lambda_tot: f64, ell: f64, ka: f64, kd: f64) -> f64 {
    let mut p_n = (-lambda_tot).exp();
    let mut total = 0.0;
    for n in 0..=250 {
        if n > 0 {
            p_n *= lambda_tot / n as f64;
        }
        let loss = n as f64 * ell;
        let tr = (loss - ka).max(0.0).min(kd - ka);
        total += p_n * tr;
        if p_n < 1e-18 && n as f64 > lambda_tot + 30.0 {
            break;
        }
    }
    total
}

#[test]
fn zero_contagion_exact_compound_poisson_reduction_pmf_and_tranches() {
    // Test piecewise-constant baseline theta(t) with delta_self = 0, rho_ext = 0.
    let lam0 = 1.6_f64;
    let kappa = 0.7_f64;
    let baseline = PiecewiseBaselineIntensity::piecewise(vec![2.0, 5.0], vec![1.1, 1.9]);
    let horizon = 5.0;

    // Exact deterministic integrated intensity Lambda(T) over [0, 2) and [2, 5]:
    let e2 = (-kappa * 2.0).exp();
    let lam_at_2 = 1.1 + (lam0 - 1.1) * e2;
    let int_0_2 = 1.1 * 2.0 + (lam0 - 1.1) * (1.0 - e2) / kappa;
    let e3 = (-kappa * 3.0).exp();
    let int_2_5 = 1.9 * 3.0 + (lam_at_2 - 1.9) * (1.0 - e3) / kappa;
    let lambda_tot = int_0_2 + int_2_5;

    // 1. Fixed severity: exact Poisson PMF & tranche expectations (< 1e-12).
    let ell = 0.008;
    let params_fixed = HawkesContagionParams {
        initial_intensity: lam0,
        mean_reversion: kappa,
        baseline: baseline.clone(),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: ell },
        ext_arrival_rate: 0.0,
        ext_excitation: 0.0,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };
    let mom = hawkes_analytical_moments(&params_fixed, horizon).unwrap();
    assert!((mom.expected_default_count - lambda_tot).abs() < 1e-13);
    assert!((mom.variance_default_count - lambda_tot).abs() < 1e-13);
    assert!((mom.expected_cumulative_loss - ell * lambda_tot).abs() < 1e-14);
    assert!((mom.variance_cumulative_loss - ell * ell * lambda_tot).abs() < 1e-15);

    let cfg = HawkesFourierConfig::default();
    let pmf = hawkes_default_count_pmf(&params_fixed, horizon, 40, cfg).unwrap();
    let mut exact_p = (-lambda_tot).exp();
    for (m, &pm) in pmf.iter().enumerate() {
        if m > 0 {
            exact_p *= lambda_tot / m as f64;
        }
        assert!(
            (pm - exact_p).abs() < 1e-12,
            "Poisson PMF mismatch at m={m}: got {pm}, exact {exact_p}"
        );
    }

    let tranches = [(0.0, 0.03), (0.03, 0.07), (0.07, 0.15), (0.15, 1.0)];
    let els_fixed =
        hawkes_expected_tranche_losses_batch(&params_fixed, horizon, &tranches, cfg).unwrap();
    for (&(ka, kd), &el) in tranches.iter().zip(els_fixed.iter()) {
        let exact = exact_compound_poisson_fixed_el(lambda_tot, ell, ka, kd);
        assert!(
            (el - exact).abs() < 1e-12,
            "Fixed CP tranche [{ka}, {kd}] mismatch: got {el}, exact {exact}"
        );
    }

    // 2. Exponential severity: exact analytical Gamma-series vs Damped COS (< 1e-11).
    let mu_exp = 0.012;
    let params_exp = HawkesContagionParams {
        loss_distribution: HawkesJumpDistribution::Exponential { mean: mu_exp },
        ..params_fixed.clone()
    };
    let cfg_cos = HawkesFourierConfig {
        method: HawkesInversionMethod::DampedCos,
        ..HawkesFourierConfig::default()
    };
    let els_exp =
        hawkes_expected_tranche_losses_batch(&params_exp, horizon, &tranches, cfg_cos).unwrap();
    for (&(ka, kd), &el) in tranches.iter().zip(els_exp.iter()) {
        let exact = (kd - ka) + exact_compound_poisson_gamma_put(lambda_tot, 1, mu_exp, ka)
            - exact_compound_poisson_gamma_put(lambda_tot, 1, mu_exp, kd);
        assert!(
            (el - exact).abs() < 1e-11,
            "Exponential CP tranche [{ka}, {kd}] mismatch: got {el:.14}, exact {exact:.14}, err={:.3e}",
            (el - exact).abs()
        );
    }

    // 3. Gamma(shape=2, scale=0.006) severity: exact analytical Gamma-series vs Damped COS (< 1e-12).
    let params_gam = HawkesContagionParams {
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: 2.0,
            scale: 0.006,
        },
        ..params_fixed
    };
    let els_gam =
        hawkes_expected_tranche_losses_batch(&params_gam, horizon, &tranches, cfg).unwrap();
    for (&(ka, kd), &el) in tranches.iter().zip(els_gam.iter()) {
        let exact = (kd - ka) + exact_compound_poisson_gamma_put(lambda_tot, 2, 0.006, ka)
            - exact_compound_poisson_gamma_put(lambda_tot, 2, 0.006, kd);
        assert!(
            (el - exact).abs() < 1e-11,
            "Gamma CP tranche [{ka}, {kd}] mismatch: got {el:.14}, exact {exact:.14}, err={:.3e}",
            (el - exact).abs()
        );
    }
}

#[test]
fn analytical_moments_match_riccati_dual2_cumulants_all_distributions_and_near_critical() {
    let ric_cfg = HawkesRiccatiConfig::default();
    let baseline = PiecewiseBaselineIntensity::piecewise(vec![1.5, 3.5, 5.0], vec![1.2, 2.0, 1.4]);
    let dists = vec![
        HawkesJumpDistribution::Fixed { loss: 0.01 },
        HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.005, 0.012, 0.025],
            probabilities: vec![0.5, 0.35, 0.15],
        },
        HawkesJumpDistribution::Exponential { mean: 0.012 },
        HawkesJumpDistribution::Gamma {
            shape: 2.5,
            scale: 0.005,
        },
    ];

    for dist in dists {
        // Test BOTH standard subcritical AND near-critical small |kappa_hat * dt| (< 0.05) Taylor path!
        for &delta_self in &[32.0, 99.2] {
            let p_f64 = HawkesContagionParams {
                initial_intensity: 1.5,
                mean_reversion: 1.25,
                baseline: baseline.clone(),
                self_excitation: delta_self,
                loss_distribution: dist.clone(),
                ext_arrival_rate: 0.45,
                ext_excitation: 0.85,
                ext_shock_distribution: HawkesJumpDistribution::Exponential { mean: 0.35 },
            };
            let mom = hawkes_analytical_moments(&p_f64, 5.0).unwrap();

            // Lift params into Dual2<3> with variables (u, v, w) = (0, 0, 0):
            // log Phi(u, v, w) derivatives give exact 1st & 2nd cumulants of (L_T, N_T, lambda_T)!
            let p_d2 = HawkesContagionParams {
                initial_intensity: Dual2::<3>::from_value(p_f64.initial_intensity),
                mean_reversion: Dual2::from_value(p_f64.mean_reversion),
                baseline: PiecewiseBaselineIntensity::piecewise(
                    p_f64.baseline.knot_times.clone(),
                    p_f64
                        .baseline
                        .levels
                        .iter()
                        .copied()
                        .map(Dual2::from_value)
                        .collect(),
                ),
                self_excitation: Dual2::from_value(p_f64.self_excitation),
                loss_distribution: match &p_f64.loss_distribution {
                    HawkesJumpDistribution::Fixed { loss } => HawkesJumpDistribution::Fixed {
                        loss: Dual2::from_value(*loss),
                    },
                    HawkesJumpDistribution::DiscreteTable {
                        losses,
                        probabilities,
                    } => HawkesJumpDistribution::DiscreteTable {
                        losses: losses.iter().copied().map(Dual2::from_value).collect(),
                        probabilities: probabilities
                            .iter()
                            .copied()
                            .map(Dual2::from_value)
                            .collect(),
                    },
                    HawkesJumpDistribution::Exponential { mean } => {
                        HawkesJumpDistribution::Exponential {
                            mean: Dual2::from_value(*mean),
                        }
                    }
                    HawkesJumpDistribution::Gamma { shape, scale } => {
                        HawkesJumpDistribution::Gamma {
                            shape: Dual2::from_value(*shape),
                            scale: Dual2::from_value(*scale),
                        }
                    }
                },
                ext_arrival_rate: Dual2::from_value(p_f64.ext_arrival_rate),
                ext_excitation: Dual2::from_value(p_f64.ext_excitation),
                ext_shock_distribution: HawkesJumpDistribution::Exponential {
                    mean: Dual2::from_value(0.35),
                },
            };

            let u = HawkesComplex::from_real(Dual2::<3>::variable(0.0, 0));
            let v = HawkesComplex::from_real(Dual2::<3>::variable(0.0, 1));
            let w = HawkesComplex::from_real(Dual2::<3>::variable(0.0, 2));
            let res = hawkes_joint_laplace_transform(&p_d2, 5.0, u, v, w, ric_cfg).unwrap();
            let k_log = res.log_transform.re;

            assert!(
                (mom.expected_cumulative_loss - k_log.d1[0]).abs()
                    < 1e-10 * (1.0 + mom.expected_cumulative_loss)
            );
            assert!(
                (mom.expected_default_count - k_log.d1[1]).abs()
                    < 1e-10 * (1.0 + mom.expected_default_count)
            );
            assert!(
                (mom.expected_intensity - k_log.d1[2]).abs()
                    < 1e-10 * (1.0 + mom.expected_intensity)
            );
            assert!(
                (mom.variance_cumulative_loss - k_log.d2[0][0]).abs()
                    < 1e-9 * (1.0 + mom.variance_cumulative_loss)
            );
            assert!(
                (mom.variance_default_count - k_log.d2[1][1]).abs()
                    < 1e-9 * (1.0 + mom.variance_default_count)
            );
            assert!(
                (mom.variance_intensity - k_log.d2[2][2]).abs()
                    < 1e-9 * (1.0 + mom.variance_intensity)
            );
            assert!(
                (mom.cov_loss_intensity - k_log.d2[0][2]).abs()
                    < 1e-9 * (1.0 + mom.cov_loss_intensity.abs())
            );
            assert!(
                (mom.cov_count_intensity - k_log.d2[1][2]).abs()
                    < 1e-9 * (1.0 + mom.cov_count_intensity.abs())
            );
        }
    }
}

#[test]
fn ogata_mc_crosschecks_moments_tranches_kth_survival_and_conditional_intensity() {
    let horizon = 5.0;
    let params = HawkesContagionParams {
        initial_intensity: 1.4,
        mean_reversion: 1.2,
        baseline: PiecewiseBaselineIntensity::piecewise(vec![2.0, 5.0], vec![1.0, 1.6]),
        self_excitation: 55.0,
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: 2.0,
            scale: 0.005, // mean 0.01, branching ratio = 0.55 / 1.2 = 0.4583
        },
        ext_arrival_rate: 0.40,
        ext_excitation: 0.70,
        ext_shock_distribution: HawkesJumpDistribution::Exponential { mean: 0.50 },
    };

    let tranches = vec![(0.0, 0.05), (0.05, 0.12), (0.12, 0.25), (0.25, 1.0)];
    let kth_orders = vec![1, 3, 6, 12, 20];
    let mc_cfg = HawkesMcConfig {
        num_paths: 40_000,
        seed: 2026_1217,
        horizon,
        tranches: tranches.clone(),
        kth_orders: kth_orders.clone(),
        max_events_per_path: 200_000,
    };
    let mc = simulate_hawkes_contagion_mc(&params, &mc_cfg).unwrap();
    let mom = hawkes_analytical_moments(&params, horizon).unwrap();
    let fcfg = HawkesFourierConfig::default();

    // 1. Moments within 3 SE of exact analytical formulas.
    assert!((mc.mean_intensity - mom.expected_intensity).abs() < 3.0 * mc.se_intensity);
    assert!((mc.mean_default_count - mom.expected_default_count).abs() < 3.0 * mc.se_default_count);
    assert!(
        (mc.mean_cumulative_loss - mom.expected_cumulative_loss).abs()
            < 3.0 * mc.se_cumulative_loss
    );
    // Variance parity (within 5% relative MC noise at 40k paths).
    assert!(
        (mc.var_default_count - mom.variance_default_count).abs() / mom.variance_default_count
            < 0.06
    );
    assert!(
        (mc.var_cumulative_loss - mom.variance_cumulative_loss).abs()
            / mom.variance_cumulative_loss
            < 0.06
    );
    assert!((mc.mean_ext_shock_count - 0.40 * horizon).abs() < 0.03);

    // 2. Conditional contagion intensity strictly elevated when defaults have occurred.
    assert!(
        mc.conditional_intensity_given_default > mc.conditional_intensity_given_no_default,
        "contagion intensity should be higher given defaults: {} vs {}",
        mc.conditional_intensity_given_default,
        mc.conditional_intensity_given_no_default
    );

    // 3. Fourier tranche expected losses match Ogata MC (< 3 SE).
    let fourier_els =
        hawkes_expected_tranche_losses_batch(&params, horizon, &tranches, fcfg).unwrap();
    for (i, (&el_f, &(el_mc, se_mc))) in fourier_els
        .iter()
        .zip(mc.tranche_expected_losses.iter())
        .enumerate()
    {
        assert!(
            (el_f - el_mc).abs() < 3.0 * se_mc.max(1e-6),
            "Tranche {i} Fourier vs MC mismatch: fourier={el_f:.6}, mc={el_mc:.6}, se={se_mc:.6}"
        );
    }

    // 4. Exact DFT k-th-to-default survival matches Ogata MC (< 3 SE).
    let pmf = hawkes_default_count_pmf(&params, horizon, 60, fcfg).unwrap();
    for (&k, &(q_mc, se_mc)) in kth_orders.iter().zip(mc.kth_survival_probs.iter()) {
        let q_dft: f64 = pmf.iter().take(k).sum();
        assert!(
            (q_dft - q_mc).abs() < 3.0 * se_mc.max(1e-4),
            "k={k} survival DFT vs MC mismatch: dft={q_dft:.6}, mc={q_mc:.6}, se={se_mc:.6}"
        );
    }
}

#[test]
fn tranche_sum_conservation_and_contagion_convexity_uplift() {
    let horizon = 5.0;
    let schedule = quarterly_schedule(5);
    let discount = HawkesDiscountCurve::FlatRate(0.03);
    let fcfg = HawkesFourierConfig::default();

    // 1. Exact tranche-sum conservation across ALL 4 severity distributions (< 1e-13).
    let partition = [
        (0.0, 0.03),
        (0.03, 0.07),
        (0.07, 0.15),
        (0.15, 0.30),
        (0.30, 1.0),
    ];
    let dists = [
        HawkesJumpDistribution::Fixed { loss: 0.008 },
        HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.005, 0.010, 0.020],
            probabilities: vec![0.5, 0.3, 0.2],
        },
        HawkesJumpDistribution::Exponential { mean: 0.01 },
        HawkesJumpDistribution::Gamma {
            shape: 2.0,
            scale: 0.005,
        },
    ];
    for dist in dists {
        let p = HawkesContagionParams {
            initial_intensity: 1.2,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(1.2),
            self_excitation: 40.0,
            loss_distribution: dist,
            ext_arrival_rate: 0.3,
            ext_excitation: 0.5,
            ext_shock_distribution: HawkesJumpDistribution::Exponential { mean: 0.4 },
        };
        let capped = hawkes_expected_capped_portfolio_loss(&p, horizon, fcfg).unwrap();
        let part_els = hawkes_expected_tranche_losses_batch(&p, horizon, &partition, fcfg).unwrap();
        let sum_els: f64 = part_els.iter().sum();
        assert!(
            (sum_els - capped).abs() < 1e-13,
            "Tranche sum conservation violated: sum={sum_els:.15}, capped={capped:.15}"
        );
    }

    // 2. Equal-mean convex order / clustering convexity uplift:
    //    Match E[L_T] exactly between zero-contagion Poisson and strong self-exciting + macro contagion!
    let ell = 0.006;
    let p_contagion = HawkesContagionParams {
        initial_intensity: 0.8,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(0.8),
        self_excitation: 100.0, // branching ratio eta = 0.60
        loss_distribution: HawkesJumpDistribution::Fixed { loss: ell },
        ext_arrival_rate: 0.4,
        ext_excitation: 1.2,
        ext_shock_distribution: HawkesJumpDistribution::Exponential { mean: 0.5 },
    };
    let mom_c = hawkes_analytical_moments(&p_contagion, horizon).unwrap();
    let eq_rate = mom_c.expected_default_count / horizon;
    let p_poisson = HawkesContagionParams::self_exciting_flat(
        eq_rate,
        1.0,
        eq_rate,
        0.0,
        HawkesJumpDistribution::Fixed { loss: ell },
    );
    let mom_p = hawkes_analytical_moments(&p_poisson, horizon).unwrap();
    assert!((mom_c.expected_cumulative_loss - mom_p.expected_cumulative_loss).abs() < 1e-13);
    assert!(mom_c.variance_cumulative_loss > 3.0 * mom_p.variance_cumulative_loss);

    let eq_c = hawkes_expected_tranche_losses_batch(
        &p_contagion,
        horizon,
        &[(0.0, 0.06), (0.12, 0.30)],
        fcfg,
    )
    .unwrap();
    let eq_p = hawkes_expected_tranche_losses_batch(
        &p_poisson,
        horizon,
        &[(0.0, 0.06), (0.12, 0.30)],
        fcfg,
    )
    .unwrap();
    // Equity residual value E[(K_D - L_T)_+] = K_D - EL(0, K_D) rises strictly under contagion clustering!
    let equity_residual_c = 0.06 - eq_c[0];
    let equity_residual_p = 0.06 - eq_p[0];
    assert!(
        equity_residual_c > equity_residual_p,
        "equity convexity uplift failed"
    );
    // Senior tail tranche [12%, 30%] expected loss rises dramatically under contagion clustering!
    assert!(
        eq_c[1] > 5.0 * eq_p[1],
        "senior tail clustering uplift failed"
    );

    // 3. Fixed-baseline contagion amplification convexity (dEL/ddelta > 0 and d^2EL/ddelta^2 > 0 via Dual2)
    //    on both the mezzanine/senior tranche [7%, 15%] and full index [0%, 100%].
    let p_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<1>::from_value(1.2),
        Dual2::from_value(1.0),
        Dual2::from_value(1.2),
        Dual2::variable(50.0, 0),
        HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.008),
        },
    );
    let tr_spec_d2 = HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: Dual2::from_value(0.07),
        detachment: Dual2::from_value(0.15),
        tranche_notional: Dual2::from_value(10_000_000.0),
        running_spread: Dual2::from_value(0.01),
        upfront_fraction: Dual2::from_value(0.0),
        payment_times: schedule.clone(),
        accrual_fractions: Vec::new(),
        discount: HawkesDiscountCurve::FlatRate(Dual2::from_value(0.03)),
    };
    let rep_d2 = price_hawkes_cdo_tranche(&p_d2, &tr_spec_d2, fcfg).unwrap();
    assert!(rep_d2.fair_tranche_spread.d1[0] > 0.0);
    assert!(rep_d2.fair_tranche_spread.d2[0][0] > 0.0);
    let idx_el_d2 = hawkes_expected_capped_portfolio_loss(&p_d2, horizon, fcfg).unwrap();
    assert!(idx_el_d2.d1[0] > 0.0);
    assert!(idx_el_d2.d2[0][0] > 0.0);

    // 4. Buyer/Seller symmetry & par spread / upfront identity.
    let p_f = HawkesContagionParams::self_exciting_flat(
        1.2,
        1.0,
        1.2,
        50.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );
    let spec_b = HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: 0.03,
        detachment: 0.07,
        tranche_notional: 10_000_000.0,
        running_spread: 0.01,
        upfront_fraction: 0.02,
        payment_times: schedule.clone(),
        accrual_fractions: Vec::new(),
        discount: discount.clone(),
    };
    let rep_b = price_hawkes_cdo_tranche(&p_f, &spec_b, fcfg).unwrap();
    let rep_s = price_hawkes_cdo_tranche(
        &p_f,
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Seller,
            ..spec_b.clone()
        },
        fcfg,
    )
    .unwrap();
    assert!((rep_b.npv + rep_s.npv).abs() < 1e-8);
    let rep_par = price_hawkes_cdo_tranche(
        &p_f,
        &HawkesCdoTrancheSpec {
            running_spread: rep_b.fair_tranche_spread,
            upfront_fraction: 0.0,
            ..spec_b.clone()
        },
        fcfg,
    )
    .unwrap();
    assert!(rep_par.npv.abs() < 1e-8);
    let rep_upf = price_hawkes_cdo_tranche(
        &p_f,
        &HawkesCdoTrancheSpec {
            upfront_fraction: rep_b.fair_upfront_fraction,
            ..spec_b
        },
        fcfg,
    )
    .unwrap();
    assert!(rep_upf.npv.abs() < 1e-8);
}

#[test]
fn kth_to_default_dft_pmf_monotonicity_and_ad_parity() {
    let params = HawkesContagionParams {
        initial_intensity: 1.1,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(1.3),
        self_excitation: 38.0,
        loss_distribution: HawkesJumpDistribution::Exponential { mean: 0.01 },
        ext_arrival_rate: 0.25,
        ext_excitation: 0.6,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 0.4 },
    };
    let fcfg = HawkesFourierConfig::default();
    let schedule = quarterly_schedule(5);
    let discount = HawkesDiscountCurve::FlatRate(0.025);

    // 1. Full DFT PMF sums to 1.0 (< 1e-12) and matches DampedCos Fixed consistency.
    let pmf = hawkes_default_count_pmf(&params, 5.0, 255, fcfg).unwrap();
    let sum_pmf: f64 = pmf.iter().sum();
    assert!((sum_pmf - 1.0).abs() < 1e-12, "PMF sum = {sum_pmf}");
    assert!(pmf.iter().all(|&p| p >= -1e-13));

    // 2. Monotonic survival across k = 1..=6 and monotonic decreasing fair spreads.
    let mut prev_q = 0.0;
    let mut prev_s = f64::INFINITY;
    for k in 1..=6 {
        let rep = price_hawkes_kth_to_default(
            &params,
            &HawkesKthToDefaultSpec {
                side: ProtectionSide::Buyer,
                default_order_k: k,
                notional: 10_000_000.0,
                recovery_rate: 0.40,
                running_spread: 0.01,
                payment_times: schedule.clone(),
                accrual_fractions: Vec::new(),
                discount: discount.clone(),
            },
            fcfg,
        )
        .unwrap();
        let q_term = *rep.survival_curve.last().unwrap();
        assert!(q_term >= prev_q - 1e-14, "survival not monotonic in k={k}");
        assert!(rep.survival_curve.windows(2).all(|w| w[1] <= w[0] + 1e-13));
        assert!(
            rep.fair_spread < prev_s,
            "fair spread not decreasing in k={k}"
        );
        prev_q = q_term;
        prev_s = rep.fair_spread;
    }

    // 3. Dual & TapeVar AD parity vs central FD on 2nd-to-default fair spread w.r.t. (lambda_0, delta_self).
    let eval_k2 = |lam0: f64, delta: f64| -> f64 {
        let mut p = params.clone();
        p.initial_intensity = lam0;
        p.self_excitation = delta;
        price_hawkes_kth_to_default(
            &p,
            &HawkesKthToDefaultSpec {
                side: ProtectionSide::Buyer,
                default_order_k: 2,
                notional: 1.0,
                recovery_rate: 0.40,
                running_spread: 0.01,
                payment_times: schedule.clone(),
                accrual_fractions: Vec::new(),
                discount: discount.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_spread
    };
    let h_l = 1e-5;
    let h_d = 1e-3;
    let fd_l = (eval_k2(1.1 + h_l, 38.0) - eval_k2(1.1 - h_l, 38.0)) / (2.0 * h_l);
    let fd_d = (eval_k2(1.1, 38.0 + h_d) - eval_k2(1.1, 38.0 - h_d)) / (2.0 * h_d);

    let p_d = HawkesContagionParams {
        initial_intensity: Dual::<2>::variable(1.1, 0),
        mean_reversion: Dual::from_value(1.0),
        baseline: PiecewiseBaselineIntensity::constant(Dual::from_value(1.3)),
        self_excitation: Dual::variable(38.0, 1),
        loss_distribution: HawkesJumpDistribution::Exponential {
            mean: Dual::from_value(0.01),
        },
        ext_arrival_rate: Dual::from_value(0.25),
        ext_excitation: Dual::from_value(0.6),
        ext_shock_distribution: HawkesJumpDistribution::Fixed {
            loss: Dual::from_value(0.4),
        },
    };
    let rep_d = price_hawkes_kth_to_default(
        &p_d,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 2,
            notional: Dual::one(),
            recovery_rate: Dual::from_value(0.40),
            running_spread: Dual::from_value(0.01),
            payment_times: schedule.clone(),
            accrual_fractions: Vec::new(),
            discount: HawkesDiscountCurve::FlatRate(Dual::from_value(0.025)),
        },
        fcfg,
    )
    .unwrap();
    assert!((rep_d.fair_spread.d[0] - fd_l).abs() < 1e-7 * fd_l.abs().max(1.0));
    assert!((rep_d.fair_spread.d[1] - fd_d).abs() < 1e-7 * fd_d.abs().max(1.0));

    let _guard = TapeScope::guard_with_capacity(262_144);
    let (lam_tv, del_tv) = TapeScope::with_active(|t| (t.input(1.1), t.input(38.0)));
    let p_tv = HawkesContagionParams {
        initial_intensity: lam_tv,
        mean_reversion: TapeVar::from_f64(1.0),
        baseline: PiecewiseBaselineIntensity::constant(TapeVar::from_f64(1.3)),
        self_excitation: del_tv,
        loss_distribution: HawkesJumpDistribution::Exponential {
            mean: TapeVar::from_f64(0.01),
        },
        ext_arrival_rate: TapeVar::from_f64(0.25),
        ext_excitation: TapeVar::from_f64(0.6),
        ext_shock_distribution: HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.4),
        },
    };
    let rep_tv = price_hawkes_kth_to_default(
        &p_tv,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 2,
            notional: TapeVar::one(),
            recovery_rate: TapeVar::from_f64(0.40),
            running_spread: TapeVar::from_f64(0.01),
            payment_times: schedule,
            accrual_fractions: Vec::new(),
            discount: HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.025)),
        },
        fcfg,
    )
    .unwrap();
    let grad_tv = TapeScope::gradient_from(rep_tv.fair_spread);
    assert!((grad_tv.gradient(lam_tv) - rep_d.fair_spread.d[0]).abs() < 1e-11);
    assert!((grad_tv.gradient(del_tv) - rep_d.fair_spread.d[1]).abs() < 1e-11);
}

#[test]
fn constituent_thinning_correlation_and_poisson_independence() {
    let ric = HawkesRiccatiConfig::default();
    let spec = HawkesConstituentThinningSpec {
        constituent_weights: vec![1.0, 2.0, 3.0, 4.0],
        horizon: 5.0,
        payment_times: quarterly_schedule(5),
        recovery_rate: 0.40,
        discount: HawkesDiscountCurve::FlatRate(0.03),
    };

    // 1. Zero contagion => independent thinned Poisson processes => rho_ij == 0 exactly.
    let p_ind = HawkesContagionParams::self_exciting_flat(
        2.0,
        1.0,
        2.0,
        0.0,
        HawkesJumpDistribution::Fixed { loss: 0.01 },
    );
    let r_ind = thin_hawkes_to_constituents(&p_ind, &spec, ric).unwrap();
    let thin = |constituent_weights| {
        let scaled = HawkesConstituentThinningSpec {
            constituent_weights,
            ..spec.clone()
        };
        thin_hawkes_to_constituents(&p_ind, &scaled, ric)
    };
    let reference = thin(vec![2.0, 1.0]).unwrap();
    for w in [f64::MAX, f64::from_bits(2)] {
        assert_eq!(thin(vec![w, 0.5 * w]).unwrap(), reference);
    }
    assert!(matches!(
        thin(vec![f64::MAX, f64::MIN_POSITIVE]),
        Err(HawkesContagionError::NonFiniteResult(_))
    ));

    for (i, row) in r_ind.pairwise_default_correlation.iter().enumerate() {
        for &rho in row.iter().skip(i + 1) {
            assert!(
                rho.abs() < 1e-12,
                "Poisson thinning must yield zero pairwise correlation"
            );
        }
    }

    // 2. Active contagion => strictly positive pairwise default correlation & spread ordering.
    let p_cont = HawkesContagionParams {
        initial_intensity: 1.5,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(1.5),
        self_excitation: 60.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.01 },
        ext_arrival_rate: 0.4,
        ext_excitation: 0.8,
        ext_shock_distribution: HawkesJumpDistribution::Exponential { mean: 0.5 },
    };
    let r_cont = thin_hawkes_to_constituents(&p_cont, &spec, ric).unwrap();
    for i in 0..3 {
        assert!(r_cont.constituent_survival_probs[i] > r_cont.constituent_survival_probs[i + 1]);
        assert!(r_cont.constituent_fair_spreads[i] < r_cont.constituent_fair_spreads[i + 1]);
    }
    for (i, row) in r_cont.pairwise_default_correlation.iter().enumerate() {
        for &rho in row.iter().skip(i + 1) {
            assert!(
                rho > 0.02,
                "contagion must induce strictly positive default correlation"
            );
        }
    }
}

#[test]
fn contagion_wwr_cva_uplift_zero_coupling_mc_crosscheck_and_ad() {
    let ric = HawkesRiccatiConfig::default();
    let params = HawkesContagionParams {
        initial_intensity: 0.8,
        mean_reversion: 1.2,
        baseline: PiecewiseBaselineIntensity::constant(0.8),
        self_excitation: 55.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.01 }, // eta = 0.55/1.2 = 0.458
        ext_arrival_rate: 0.35,
        ext_excitation: 0.60,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 0.50 },
    };
    let times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let epe = vec![1.2e6, 2.0e6, 2.2e6, 1.5e6, 0.8e6];

    let base_spec = HawkesContagionWwrCvaSpec {
        idiosyncratic_hazard: 0.01,
        cpty_contagion_beta: 0.03,
        exposure_intensity_coupling: 0.0,
        exposure_loss_coupling: 0.0,
        recovery_rate: 0.40,
        exposure_times: times.clone(),
        exposure_profile: epe.clone(),
        epe_at_zero: 0.5e6,
        discount: HawkesDiscountCurve::FlatRate(0.03),
        quadrature_order: 16,
    };

    // 1. Zero exposure coupling => exact reduction to independent CVA (uplift == 0).
    let rep_zero = price_hawkes_contagion_wwr_cva(&params, &base_spec, ric).unwrap();
    assert!(rep_zero.independent_cva > 0.0);
    assert!(rep_zero.wwr_uplift.abs() < 1e-12 * rep_zero.independent_cva);
    assert!((rep_zero.wwr_multiplier - 1.0).abs() < 1e-12);

    // 2. Zero counterparty contagion beta => exposure coupling produces zero WWR uplift.
    let rep_nobeta = price_hawkes_contagion_wwr_cva(
        &params,
        &HawkesContagionWwrCvaSpec {
            cpty_contagion_beta: 0.0,
            exposure_intensity_coupling: 0.30,
            exposure_loss_coupling: 2.0,
            ..base_spec.clone()
        },
        ric,
    )
    .unwrap();
    assert!(rep_nobeta.wwr_uplift.abs() < 1e-10 * rep_nobeta.independent_cva);

    // 3. Active WWR coupling => strictly positive uplift; RWR negative coupling => negative uplift.
    let wwr_spec = HawkesContagionWwrCvaSpec {
        exposure_intensity_coupling: 0.30,
        exposure_loss_coupling: 1.5,
        ..base_spec.clone()
    };
    let rep_wwr = price_hawkes_contagion_wwr_cva(&params, &wwr_spec, ric).unwrap();
    assert!(rep_wwr.wwr_cva > rep_wwr.independent_cva);
    assert!(rep_wwr.wwr_uplift > 0.0);
    assert!(rep_wwr.wwr_multiplier > 1.05);
    assert!((rep_wwr.independent_cva - rep_zero.independent_cva).abs() < 1e-10);

    let rep_rwr = price_hawkes_contagion_wwr_cva(
        &params,
        &HawkesContagionWwrCvaSpec {
            exposure_intensity_coupling: -0.30,
            exposure_loss_coupling: -1.5,
            ..base_spec.clone()
        },
        ric,
    )
    .unwrap();
    assert!(rep_rwr.wwr_uplift < 0.0);

    // 4. Independent Ogata thinning pathwise MC cross-check of WWR-CVA (< 3 SE)!
    let n_paths = 25_000usize;
    let grid_n = 100usize;
    let dt_grid = 5.0 / grid_n as f64;
    let mut sum_e_factor = vec![0.0; grid_n];
    let mut raw_wwr_paths = vec![vec![0.0; grid_n]; n_paths];
    let mut ind_paths = vec![0.0; n_paths];
    let rng = PhiloxRng::new(987654321);

    let eval_epe = |t: f64| -> f64 {
        let idx = times.partition_point(|&x| x < t);
        if idx == 0 {
            0.5e6 * (1.0 - t / times[0]) + epe[0] * (t / times[0])
        } else {
            let (t0, t1) = (times[idx - 1], times[idx]);
            let w = (t - t0) / (t1 - t0);
            epe[idx - 1] * (1.0 - w) + epe[idx] * w
        }
    };

    for path in 0..n_paths {
        let mut step_ctr = 0u32;
        let mut ubuf = [0.0; 4];
        let mut uidx = 4usize;
        let mut next_u = || {
            if uidx >= 4 {
                ubuf = rng.uniform4(path as u64, step_ctr);
                step_ctr += 1;
                uidx = 0;
            }
            let v = ubuf[uidx];
            uidx += 1;
            v
        };
        let mut lam = params.initial_intensity;
        let mut cum_l = 0.0;
        let mut int_lam = 0.0;
        let mut t = 0.0;
        let kappa = params.mean_reversion;
        let theta = params.baseline.levels[0];

        for g in 0..grid_n {
            let t_end = (g + 1) as f64 * dt_grid;
            // Exact Ogata thinning across [t, t_end] accumulating exact int_lam!
            while t < t_end {
                let rate_bar = lam.max(theta) + params.ext_arrival_rate;
                let dt = -next_u().ln() / rate_bar;
                let seg = dt.min(t_end - t);
                int_lam += theta * seg + (lam - theta) * (1.0 - (-kappa * seg).exp()) / kappa;
                lam = theta + (lam - theta) * (-kappa * seg).exp();
                t += seg;
                if t >= t_end - 1e-15 {
                    break;
                }
                let u_acc = next_u() * rate_bar;
                if u_acc < lam {
                    cum_l += 0.01;
                    lam += params.self_excitation * 0.01;
                } else if u_acc < lam + params.ext_arrival_rate {
                    lam += params.ext_excitation * 0.50;
                }
            }
            let t_mid = t_end;
            let df = (-0.03 * t_mid).exp();
            let surv = (-(0.01 * t_mid + 0.03 * int_lam)).exp();
            let haz = 0.01 + 0.03 * lam;
            let e_fac = (0.30 * lam + 1.5 * cum_l).exp();
            sum_e_factor[g] += e_fac;
            let base_w = 0.60 * df * eval_epe(t_mid) * haz * surv * dt_grid;
            ind_paths[path] += base_w;
            raw_wwr_paths[path][g] = base_w * e_fac;
        }
    }
    let mean_ind = ind_paths.iter().sum::<f64>() / n_paths as f64;
    let var_ind = ind_paths
        .iter()
        .map(|x| (x - mean_ind).powi(2))
        .sum::<f64>()
        / (n_paths - 1) as f64;
    let se_ind = (var_ind / n_paths as f64).sqrt();

    let wwr_paths: Vec<f64> = raw_wwr_paths
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(g, &v)| v / (sum_e_factor[g] / n_paths as f64))
                .sum::<f64>()
        })
        .collect();
    let mean_wwr = wwr_paths.iter().sum::<f64>() / n_paths as f64;
    let var_wwr = wwr_paths
        .iter()
        .map(|x| (x - mean_wwr).powi(2))
        .sum::<f64>()
        / (n_paths - 1) as f64;
    let se_wwr = (var_wwr / n_paths as f64).sqrt();

    // Allow 3 SE + tiny O(dt_grid) endpoint quadrature offset (~0.3% of CVA).
    assert!(
        (rep_wwr.independent_cva - mean_ind).abs() < 3.5 * se_ind + 0.005 * rep_wwr.independent_cva,
        "Indep CVA Riccati={:.2} vs MC={:.2} (SE={:.2})",
        rep_wwr.independent_cva,
        mean_ind,
        se_ind
    );
    assert!(
        (rep_wwr.wwr_cva - mean_wwr).abs() < 3.5 * se_wwr + 0.005 * rep_wwr.wwr_cva,
        "WWR CVA Riccati={:.2} vs MC={:.2} (SE={:.2})",
        rep_wwr.wwr_cva,
        mean_wwr,
        se_wwr
    );

    // 5. Dual2 & TapeVar AD parity on WWR-CVA including AT zero coupling alpha_lam = 0!
    let eval_cva = |a_lam: f64| -> f64 {
        price_hawkes_contagion_wwr_cva(
            &params,
            &HawkesContagionWwrCvaSpec {
                exposure_intensity_coupling: a_lam,
                ..base_spec.clone()
            },
            ric,
        )
        .unwrap()
        .wwr_cva
    };
    let h = 1e-4;
    let fd1 = (eval_cva(h) - eval_cva(-h)) / (2.0 * h);
    let fd2 = (eval_cva(h) - 2.0 * eval_cva(0.0) + eval_cva(-h)) / (h * h);

    let p_d2 = HawkesContagionParams {
        initial_intensity: Dual2::<1>::from_value(params.initial_intensity),
        mean_reversion: Dual2::from_value(params.mean_reversion),
        baseline: PiecewiseBaselineIntensity::constant(Dual2::from_value(
            params.baseline.levels[0],
        )),
        self_excitation: Dual2::from_value(params.self_excitation),
        loss_distribution: HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.01),
        },
        ext_arrival_rate: Dual2::from_value(params.ext_arrival_rate),
        ext_excitation: Dual2::from_value(params.ext_excitation),
        ext_shock_distribution: HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.50),
        },
    };
    let spec_d2 = HawkesContagionWwrCvaSpec {
        idiosyncratic_hazard: Dual2::from_value(0.01),
        cpty_contagion_beta: Dual2::from_value(0.03),
        exposure_intensity_coupling: Dual2::variable(0.0, 0), // AT ZERO COUPLING!
        exposure_loss_coupling: Dual2::zero(),
        recovery_rate: Dual2::from_value(0.40),
        exposure_times: times,
        exposure_profile: epe.iter().copied().map(Dual2::from_value).collect(),
        epe_at_zero: Dual2::from_value(0.5e6),
        discount: HawkesDiscountCurve::FlatRate(Dual2::from_value(0.03)),
        quadrature_order: 16,
    };
    let rep_d2 = price_hawkes_contagion_wwr_cva(&p_d2, &spec_d2, ric).unwrap();
    assert!((rep_d2.wwr_cva.d1[0] - fd1).abs() < 1e-5 * fd1.abs().max(1.0));
    assert!((rep_d2.wwr_cva.d2[0][0] - fd2).abs() < 1e-4 * fd2.abs().max(1.0));
}

#[test]
fn calibration_simultaneous_index_and_tranches_with_dual_dual2_tapevar_ift_parity() {
    let fcfg = HawkesFourierConfig::default();
    let sched_1y = quarterly_schedule(1);
    let sched_3y = quarterly_schedule(3);
    let sched_5y = quarterly_schedule(5);
    let discount_f64 = HawkesDiscountCurve::FlatRate(0.03);

    // True underlying Hawkes process (fixed severity 0.008 -> 125 names @ 40% recovery).
    let true_p = HawkesContagionParams::self_exciting_flat(
        0.90,
        1.15,
        1.55,
        48.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );

    let price_par = |ka: f64, kd: f64, sched: &[f64]| -> f64 {
        price_hawkes_cdo_tranche(
            &true_p,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: ka,
                detachment: kd,
                tranche_notional: 1.0,
                running_spread: 0.0,
                upfront_fraction: 0.0,
                payment_times: sched.to_vec(),
                accrual_fractions: Vec::new(),
                discount: discount_f64.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_tranche_spread
    };
    let price_upf = |ka: f64, kd: f64, sched: &[f64], run: f64| -> f64 {
        price_hawkes_cdo_tranche(
            &true_p,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: ka,
                detachment: kd,
                tranche_notional: 1.0,
                running_spread: run,
                upfront_fraction: 0.0,
                payment_times: sched.to_vec(),
                accrual_fractions: Vec::new(),
                discount: discount_f64.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_upfront_fraction
    };

    let q_idx_1y = price_par(0.0, 1.0, &sched_1y);
    let q_idx_5y = price_par(0.0, 1.0, &sched_5y);
    let q_eq_upf = price_upf(0.0, 0.03, &sched_5y, 0.05);
    let q_mz_par = price_par(0.03, 0.07, &sched_5y);
    let q_sr_par = price_par(0.07, 0.15, &sched_5y);

    let guess_f64 = HawkesContagionParams::self_exciting_flat(
        1.15,
        0.90,
        1.30,
        35.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );

    // 1. Overdetermined 5-quote -> 4-parameter calibration repricing quotes to < 1e-10!
    let make_quotes = |s1: f64, s5: f64, eq: f64, mz: f64, sr: f64| {
        vec![
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_1y.clone(),
                target_spread: s1,
                weight: 20.0,
            },
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_5y.clone(),
                target_spread: s5,
                weight: 20.0,
            },
            HawkesCalibrationQuote::TrancheUpfront {
                attachment: 0.0,
                detachment: 0.03,
                payment_times: sched_5y.clone(),
                running_spread: 0.05,
                target_upfront: eq,
                weight: 1.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: 0.03,
                detachment: 0.07,
                payment_times: sched_5y.clone(),
                target_spread: mz,
                weight: 2.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: 0.07,
                detachment: 0.15,
                payment_times: sched_5y.clone(),
                target_spread: sr,
                weight: 5.0,
            },
        ]
    };

    let cal_cfg = HawkesCalibrationConfig::default();
    let rep_f64 = calibrate_hawkes_contagion_tranches(
        &guess_f64,
        &make_quotes(q_idx_1y, q_idx_5y, q_eq_upf, q_mz_par, q_sr_par),
        &discount_f64,
        cal_cfg,
    )
    .unwrap();
    assert!(
        rep_f64.max_abs_error < 1e-9,
        "max_abs_error = {:.3e}",
        rep_f64.max_abs_error
    );
    assert!((rep_f64.calibrated_params.initial_intensity - true_p.initial_intensity).abs() < 1e-6);
    assert!((rep_f64.calibrated_params.mean_reversion - true_p.mean_reversion).abs() < 1e-6);
    assert!(
        (rep_f64.calibrated_params.baseline.levels[0] - true_p.baseline.levels[0]).abs() < 1e-6
    );
    assert!((rep_f64.calibrated_params.self_excitation - true_p.self_excitation).abs() < 1e-5);

    // 2. Square (4-quote -> 4-param) AND overdetermined (5-quote -> 4-param, with small non-zero noise!)
    //    Dual, Dual2 (1st & 2nd order!), and TapeVar IFT parity vs central FD!
    let noisy_sr = q_sr_par + 0.00015; // non-zero residual overdetermined test!
    let eval_over = |s5: f64, eq: f64| -> [f64; 4] {
        let r = calibrate_hawkes_contagion_tranches(
            &guess_f64,
            &make_quotes(q_idx_1y, s5, eq, q_mz_par, noisy_sr),
            &discount_f64,
            cal_cfg,
        )
        .unwrap();
        let cp = r.calibrated_params;
        [
            cp.initial_intensity,
            cp.mean_reversion,
            cp.baseline.levels[0],
            cp.self_excitation,
        ]
    };
    let h_s5 = 2e-7;
    let h_eq = 2e-6;
    let base = eval_over(q_idx_5y, q_eq_upf);
    let p_s5 = eval_over(q_idx_5y + h_s5, q_eq_upf);
    let m_s5 = eval_over(q_idx_5y - h_s5, q_eq_upf);
    let p_eq = eval_over(q_idx_5y, q_eq_upf + h_eq);
    let m_eq = eval_over(q_idx_5y, q_eq_upf - h_eq);
    let h2_s5 = 5e-6;
    let h2_eq = 5e-5;
    let p2_s5 = eval_over(q_idx_5y + h2_s5, q_eq_upf);
    let m2_s5 = eval_over(q_idx_5y - h2_s5, q_eq_upf);
    let p2_eq = eval_over(q_idx_5y, q_eq_upf + h2_eq);
    let m2_eq = eval_over(q_idx_5y, q_eq_upf - h2_eq);
    let pp = eval_over(q_idx_5y + h2_s5, q_eq_upf + h2_eq);
    let pm = eval_over(q_idx_5y + h2_s5, q_eq_upf - h2_eq);
    let mp = eval_over(q_idx_5y - h2_s5, q_eq_upf + h2_eq);
    let mm = eval_over(q_idx_5y - h2_s5, q_eq_upf - h2_eq);

    // Dual2<2> 2-pass IFT overdetermined (non-zero residual!) check:
    let guess_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<2>::from_value(1.15),
        Dual2::from_value(0.90),
        Dual2::from_value(1.30),
        Dual2::from_value(35.0),
        HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.008),
        },
    );
    let quotes_d2 = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: Dual2::from_value(q_idx_1y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: Dual2::variable(q_idx_5y, 0),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheUpfront {
            attachment: Dual2::zero(),
            detachment: Dual2::from_value(0.03),
            payment_times: sched_5y.clone(),
            running_spread: Dual2::from_value(0.05),
            target_upfront: Dual2::variable(q_eq_upf, 1),
            weight: 1.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual2::from_value(0.03),
            detachment: Dual2::from_value(0.07),
            payment_times: sched_5y.clone(),
            target_spread: Dual2::from_value(q_mz_par),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual2::from_value(0.07),
            detachment: Dual2::from_value(0.15),
            payment_times: sched_5y.clone(),
            target_spread: Dual2::from_value(noisy_sr),
            weight: 5.0,
        },
    ];
    let rep_d2 = calibrate_hawkes_contagion_tranches(
        &guess_d2,
        &quotes_d2,
        &HawkesDiscountCurve::FlatRate(Dual2::from_value(0.03)),
        cal_cfg,
    )
    .unwrap();
    let lifted_d2 = [
        rep_d2.calibrated_params.initial_intensity,
        rep_d2.calibrated_params.mean_reversion,
        rep_d2.calibrated_params.baseline.levels[0],
        rep_d2.calibrated_params.self_excitation,
    ];
    for k in 0..4 {
        let fd_0 = (p_s5[k] - m_s5[k]) / (2.0 * h_s5);
        let fd_1 = (p_eq[k] - m_eq[k]) / (2.0 * h_eq);
        let fd_00 = (p2_s5[k] - 2.0 * base[k] + m2_s5[k]) / (h2_s5 * h2_s5);
        let fd_11 = (p2_eq[k] - 2.0 * base[k] + m2_eq[k]) / (h2_eq * h2_eq);
        let fd_01 = (pp[k] - pm[k] - mp[k] + mm[k]) / (4.0 * h2_s5 * h2_eq);
        assert!(
            (lifted_d2[k].d1[0] - fd_0).abs() < 1e-5 * fd_0.abs().max(1.0),
            "param {k} d/ds5 mismatch: ad={} fd={}",
            lifted_d2[k].d1[0],
            fd_0
        );
        assert!(
            (lifted_d2[k].d1[1] - fd_1).abs() < 1e-5 * fd_1.abs().max(1.0),
            "param {k} d/deq mismatch: ad={} fd={}",
            lifted_d2[k].d1[1],
            fd_1
        );
        assert!(
            (lifted_d2[k].d2[0][0] - fd_00).abs() < 5e-3 * fd_00.abs().max(10.0),
            "param {k} d2/ds5^2 mismatch: ad={} fd={}",
            lifted_d2[k].d2[0][0],
            fd_00
        );
        assert!(
            (lifted_d2[k].d2[1][1] - fd_11).abs() < 5e-3 * fd_11.abs().max(10.0),
            "param {k} d2/deq^2 mismatch: ad={} fd={}",
            lifted_d2[k].d2[1][1],
            fd_11
        );
        assert!(
            (lifted_d2[k].d2[0][1] - fd_01).abs() < 5e-3 * fd_01.abs().max(10.0),
            "param {k} d2/ds5deq mismatch: ad={} fd={}",
            lifted_d2[k].d2[0][1],
            fd_01
        );
    }

    // Dual<2> 1-pass IFT matches Dual2 1st derivatives to machine precision!
    let guess_d1 = HawkesContagionParams::self_exciting_flat(
        Dual::<2>::from_value(1.15),
        Dual::from_value(0.90),
        Dual::from_value(1.30),
        Dual::from_value(35.0),
        HawkesJumpDistribution::Fixed {
            loss: Dual::from_value(0.008),
        },
    );
    let quotes_d1 = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: Dual::from_value(q_idx_1y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: Dual::variable(q_idx_5y, 0),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheUpfront {
            attachment: Dual::zero(),
            detachment: Dual::from_value(0.03),
            payment_times: sched_5y.clone(),
            running_spread: Dual::from_value(0.05),
            target_upfront: Dual::variable(q_eq_upf, 1),
            weight: 1.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual::from_value(0.03),
            detachment: Dual::from_value(0.07),
            payment_times: sched_5y.clone(),
            target_spread: Dual::from_value(q_mz_par),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual::from_value(0.07),
            detachment: Dual::from_value(0.15),
            payment_times: sched_5y.clone(),
            target_spread: Dual::from_value(noisy_sr),
            weight: 5.0,
        },
    ];
    let rep_d1 = calibrate_hawkes_contagion_tranches(
        &guess_d1,
        &quotes_d1,
        &HawkesDiscountCurve::FlatRate(Dual::from_value(0.03)),
        cal_cfg,
    )
    .unwrap();
    let lifted_d1 = [
        rep_d1.calibrated_params.initial_intensity,
        rep_d1.calibrated_params.mean_reversion,
        rep_d1.calibrated_params.baseline.levels[0],
        rep_d1.calibrated_params.self_excitation,
    ];
    for k in 0..4 {
        assert!(
            (lifted_d1[k].d[0] - lifted_d2[k].d1[0]).abs()
                < 1e-10 * lifted_d2[k].d1[0].abs().max(1.0)
        );
        assert!(
            (lifted_d1[k].d[1] - lifted_d2[k].d1[1]).abs()
                < 1e-10 * lifted_d2[k].d1[1].abs().max(1.0)
        );
    }

    // TapeVar reverse-mode IFT matches Dual 1st derivatives to machine precision!
    {
        let _guard = TapeScope::guard_with_capacity(1_048_576);
        let (s5_tv, eq_tv) = TapeScope::with_active(|t| (t.input(q_idx_5y), t.input(q_eq_upf)));
        let guess_tv = HawkesContagionParams::self_exciting_flat(
            TapeVar::from_f64(1.15),
            TapeVar::from_f64(0.90),
            TapeVar::from_f64(1.30),
            TapeVar::from_f64(35.0),
            HawkesJumpDistribution::Fixed {
                loss: TapeVar::from_f64(0.008),
            },
        );
        let quotes_tv = vec![
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_1y.clone(),
                target_spread: TapeVar::from_f64(q_idx_1y),
                weight: 20.0,
            },
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_5y.clone(),
                target_spread: s5_tv,
                weight: 20.0,
            },
            HawkesCalibrationQuote::TrancheUpfront {
                attachment: TapeVar::zero(),
                detachment: TapeVar::from_f64(0.03),
                payment_times: sched_5y.clone(),
                running_spread: TapeVar::from_f64(0.05),
                target_upfront: eq_tv,
                weight: 1.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: TapeVar::from_f64(0.03),
                detachment: TapeVar::from_f64(0.07),
                payment_times: sched_5y.clone(),
                target_spread: TapeVar::from_f64(q_mz_par),
                weight: 2.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: TapeVar::from_f64(0.07),
                detachment: TapeVar::from_f64(0.15),
                payment_times: sched_5y.clone(),
                target_spread: TapeVar::from_f64(noisy_sr),
                weight: 5.0,
            },
        ];
        let rep_tv = calibrate_hawkes_contagion_tranches(
            &guess_tv,
            &quotes_tv,
            &HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
            cal_cfg,
        )
        .unwrap();
        let lifted_tv = [
            rep_tv.calibrated_params.initial_intensity,
            rep_tv.calibrated_params.mean_reversion,
            rep_tv.calibrated_params.baseline.levels[0],
            rep_tv.calibrated_params.self_excitation,
        ];
        for k in 0..4 {
            let g = TapeScope::gradient_from(lifted_tv[k]);
            assert!(
                (g.gradient(s5_tv) - lifted_d1[k].d[0]).abs()
                    < 1e-10 * lifted_d1[k].d[0].abs().max(1.0)
            );
            assert!(
                (g.gradient(eq_tv) - lifted_d1[k].d[1]).abs()
                    < 1e-10 * lifted_d1[k].d[1].abs().max(1.0)
            );
        }
    }

    // 3. Optional 5-parameter Dassios–Zhao calibration including exogenous rho_ext!
    let true_dz = HawkesContagionParams {
        initial_intensity: 0.80,
        mean_reversion: 1.20,
        baseline: PiecewiseBaselineIntensity::constant(1.10),
        self_excitation: 42.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.008 },
        ext_arrival_rate: 0.35,
        ext_excitation: 0.90,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 0.60 },
    };
    let dz_par = |ka: f64, kd: f64, sched: &[f64]| {
        price_hawkes_cdo_tranche(
            &true_dz,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: ka,
                detachment: kd,
                tranche_notional: 1.0,
                running_spread: 0.0,
                upfront_fraction: 0.0,
                payment_times: sched.to_vec(),
                accrual_fractions: Vec::new(),
                discount: discount_f64.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_tranche_spread
    };
    let dz_quotes = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: dz_par(0.0, 1.0, &sched_1y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_3y.clone(),
            target_spread: dz_par(0.0, 1.0, &sched_3y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: dz_par(0.0, 1.0, &sched_5y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.0,
            detachment: 0.03,
            payment_times: sched_5y.clone(),
            target_spread: dz_par(0.0, 0.03, &sched_5y),
            weight: 1.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.03,
            detachment: 0.07,
            payment_times: sched_5y.clone(),
            target_spread: dz_par(0.03, 0.07, &sched_5y),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.07,
            detachment: 0.15,
            payment_times: sched_5y.clone(),
            target_spread: dz_par(0.07, 0.15, &sched_5y),
            weight: 5.0,
        },
    ];
    let guess_dz = HawkesContagionParams {
        initial_intensity: 0.95,
        mean_reversion: 1.05,
        baseline: PiecewiseBaselineIntensity::constant(0.95),
        self_excitation: 35.0,
        ext_arrival_rate: 0.22,
        ..true_dz.clone()
    };
    let rep_dz = calibrate_hawkes_contagion_tranches(
        &guess_dz,
        &dz_quotes,
        &discount_f64,
        HawkesCalibrationConfig {
            calibrate_ext_arrival_rate: true,
            ..HawkesCalibrationConfig::default()
        },
    )
    .unwrap();
    assert!(
        rep_dz.max_abs_error < 1e-8,
        "5-param DZ max_abs_error={:.3e}",
        rep_dz.max_abs_error
    );
    assert!((rep_dz.calibrated_params.ext_arrival_rate - 0.35).abs() < 1e-4);
}

#[test]
fn guards_reject_supercritical_strip_breach_invalid_inputs_with_zero_tape_leak() {
    let _guard = TapeScope::guard_with_capacity(131_072);
    let (lam_tv, kap_tv, del_tv) =
        TapeScope::with_active(|t| (t.input(1.2), t.input(1.0), t.input(120.0)));
    let len0 = TapeScope::with_active(|t| t.len());

    // 1. Supercritical process rejected with SupercriticalProcess & 0 leaked tape ops.
    let p_super = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        kap_tv,
        TapeVar::from_f64(1.0),
        del_tv, // 120 * 0.01 = 1.2 >= 1.0
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.01),
        },
    );
    assert!(matches!(
        hawkes_analytical_moments(&p_super, 5.0),
        Err(HawkesContagionError::SupercriticalProcess(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    // 2. Exponential MGF strip breach (u = 120 >= 1 / 0.01 = 100) => ExplosionOrStripBreach & 0 leaked ops.
    let p_exp = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        kap_tv,
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(30.0),
        HawkesJumpDistribution::Exponential {
            mean: TapeVar::from_f64(0.01),
        },
    );
    let err_strip = hawkes_joint_laplace_transform(
        &p_exp,
        5.0,
        HawkesComplex::from_f64(105.0, 0.0),
        HawkesComplex::from_f64(0.0, 0.0),
        HawkesComplex::from_f64(0.0, 0.0),
        HawkesRiccatiConfig::default(),
    );
    assert!(matches!(
        err_strip,
        Err(HawkesContagionError::ExplosionOrStripBreach(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    // 3. Finite-horizon Riccati explosion (enforce_subcritical=false, huge delta_self, positive u/w).
    let p_expl = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        kap_tv,
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(500.0),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.1),
        },
    );
    let err_expl = hawkes_joint_laplace_transform(
        &p_expl,
        10.0,
        HawkesComplex::from_f64(5.0, 0.0),
        HawkesComplex::from_f64(0.0, 0.0),
        HawkesComplex::from_f64(1.0, 0.0),
        HawkesRiccatiConfig {
            enforce_subcritical: false,
            ..HawkesRiccatiConfig::default()
        },
    );
    assert!(matches!(
        err_expl,
        Err(HawkesContagionError::ExplosionOrStripBreach(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    // 4. WWR-CVA strip breach (excessive exposure coupling on Exponential severity) => 0 leaked ops.
    let err_cva = price_hawkes_contagion_wwr_cva(
        &p_exp,
        &HawkesContagionWwrCvaSpec {
            idiosyncratic_hazard: TapeVar::from_f64(0.01),
            cpty_contagion_beta: TapeVar::from_f64(0.02),
            exposure_intensity_coupling: TapeVar::from_f64(2.0),
            exposure_loss_coupling: TapeVar::from_f64(150.0),
            recovery_rate: TapeVar::from_f64(0.40),
            exposure_times: vec![1.0, 3.0, 5.0],
            exposure_profile: vec![TapeVar::from_f64(1e6); 3],
            epe_at_zero: TapeVar::zero(),
            discount: HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
            quadrature_order: 12,
        },
        HawkesRiccatiConfig::default(),
    );
    assert!(matches!(
        err_cva,
        Err(HawkesContagionError::ExplosionOrStripBreach(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    // 5. Invalid tranche bounds, k=0, underdetermined calibration => InvalidInput & 0 leaked ops.
    let err_tr = price_hawkes_cdo_tranche(
        &p_exp,
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            attachment: TapeVar::from_f64(0.10),
            detachment: TapeVar::from_f64(0.05),
            tranche_notional: TapeVar::one(),
            running_spread: TapeVar::zero(),
            upfront_fraction: TapeVar::zero(),
            payment_times: vec![1.0, 2.0],
            accrual_fractions: Vec::new(),
            discount: HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
        },
        HawkesFourierConfig::default(),
    );
    assert!(matches!(err_tr, Err(HawkesContagionError::InvalidInput(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    let err_k0 = price_hawkes_kth_to_default(
        &p_exp,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 0,
            notional: TapeVar::one(),
            recovery_rate: TapeVar::from_f64(0.4),
            running_spread: TapeVar::from_f64(0.01),
            payment_times: vec![1.0],
            accrual_fractions: Vec::new(),
            discount: HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
        },
        HawkesFourierConfig::default(),
    );
    assert!(matches!(err_k0, Err(HawkesContagionError::InvalidInput(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    let err_cal = calibrate_hawkes_contagion_tranches(
        &p_exp,
        &[HawkesCalibrationQuote::IndexParSpread {
            payment_times: vec![1.0, 2.0],
            target_spread: TapeVar::from_f64(0.01),
            weight: 1.0,
        }],
        &HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
        HawkesCalibrationConfig::default(),
    );
    assert!(matches!(
        err_cal,
        Err(HawkesContagionError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    // 6. Duplicate identical quotes producing singular rank-1 Jacobian => SingularCalibrationJacobian & 0 leaked ops!
    let p_fix = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        kap_tv,
        TapeVar::from_f64(1.2),
        TapeVar::from_f64(40.0),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.008),
        },
    );
    let q_dup = price_hawkes_cdo_tranche(
        &HawkesContagionParams::self_exciting_flat(
            1.2,
            1.0,
            1.2,
            40.0,
            HawkesJumpDistribution::Fixed { loss: 0.008 },
        ),
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            attachment: 0.0,
            detachment: 1.0,
            tranche_notional: 1.0,
            running_spread: 0.0,
            upfront_fraction: 0.0,
            payment_times: vec![1.0, 2.0],
            accrual_fractions: Vec::new(),
            discount: HawkesDiscountCurve::FlatRate(0.03),
        },
        HawkesFourierConfig::default(),
    )
    .unwrap()
    .fair_tranche_spread;
    let dup_quotes = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: vec![1.0, 2.0],
            target_spread: TapeVar::from_f64(q_dup),
            weight: 1.0
        };
        4
    ];
    let err_sing = calibrate_hawkes_contagion_tranches(
        &p_fix,
        &dup_quotes,
        &HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
        HawkesCalibrationConfig::default(),
    );
    assert!(matches!(
        err_sing,
        Err(HawkesContagionError::SingularCalibrationJacobian(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
}

#[test]
fn nested_hawkes_calibration_recovers_the_intensity_from_its_tranche_losses() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let model = |intensity| {
        HawkesContagionParams::self_exciting_flat(
            intensity,
            c(1.10),
            c(1.50),
            c(45.),
            HawkesJumpDistribution::Fixed { loss: c(0.008) },
        )
    };
    let x = J::variable(Dual2::variable(0.85, 0));
    let cfg = HawkesCalibrationConfig::default();
    let tranches = [(c(0.), c(0.03)), (c(0.03), c(0.07))];
    let mut quotes = vec![];
    for maturity in [1., 5.] {
        let losses =
            hawkes_expected_tranche_losses_batch(&model(x), maturity, &tranches, cfg.fourier)
                .unwrap();
        for ((attachment, detachment), target_expected_loss) in tranches.into_iter().zip(losses) {
            quotes.push(HawkesCalibrationQuote::TrancheExpectedLoss {
                attachment,
                detachment,
                maturity,
                target_expected_loss,
                weight: 1.,
            });
        }
    }
    let fit = calibrate_hawkes_contagion_tranches(
        &model(c(0.85)),
        &quotes,
        &HawkesDiscountCurve::FlatRate(c(0.03)),
        cfg,
    )
    .unwrap();
    let err = fit.calibrated_params.initial_intensity - x;
    assert!(err.v.val.abs() < 1e-12);
    assert!(err.dv.val.abs() < 1e-11);
    assert!(err.dv.d1[0].abs() < 1e-10);
    assert!(err.dv.d2[0][0].abs() < 1e-9, "{err:?}");
    for residual in fit.residuals {
        assert!(residual.dv.d2[0][0].abs() < 1e-11);
    }
}

#[test]
fn square_calibration_4x4_dual2_and_tapevar_ift_parity() {
    let fcfg = HawkesFourierConfig::default();
    let sched_1y = quarterly_schedule(1);
    let sched_5y = quarterly_schedule(5);
    let discount_f64 = HawkesDiscountCurve::FlatRate(0.03);

    let true_p = HawkesContagionParams::self_exciting_flat(
        0.85,
        1.10,
        1.50,
        45.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );
    let price_par = |ka: f64, kd: f64, sched: &[f64]| -> f64 {
        price_hawkes_cdo_tranche(
            &true_p,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: ka,
                detachment: kd,
                tranche_notional: 1.0,
                running_spread: 0.0,
                upfront_fraction: 0.0,
                payment_times: sched.to_vec(),
                accrual_fractions: Vec::new(),
                discount: discount_f64.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_tranche_spread
    };
    let s1 = price_par(0.0, 1.0, &sched_1y);
    let s5 = price_par(0.0, 1.0, &sched_5y);
    let mz = price_par(0.03, 0.07, &sched_5y);
    let sr = price_par(0.07, 0.15, &sched_5y);

    let guess_f64 = HawkesContagionParams::self_exciting_flat(
        1.05,
        0.95,
        1.30,
        35.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );
    let cal_cfg = HawkesCalibrationConfig::default();
    let eval_sq = |s5_v: f64, sr_v: f64| -> [f64; 4] {
        let qs = vec![
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_1y.clone(),
                target_spread: s1,
                weight: 20.0,
            },
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_5y.clone(),
                target_spread: s5_v,
                weight: 20.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: 0.03,
                detachment: 0.07,
                payment_times: sched_5y.clone(),
                target_spread: mz,
                weight: 2.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: 0.07,
                detachment: 0.15,
                payment_times: sched_5y.clone(),
                target_spread: sr_v,
                weight: 5.0,
            },
        ];
        let r =
            calibrate_hawkes_contagion_tranches(&guess_f64, &qs, &discount_f64, cal_cfg).unwrap();
        let cp = r.calibrated_params;
        [
            cp.initial_intensity,
            cp.mean_reversion,
            cp.baseline.levels[0],
            cp.self_excitation,
        ]
    };

    let base = eval_sq(s5, sr);
    assert!((base[0] - 0.85).abs() < 1e-7);
    assert!((base[1] - 1.10).abs() < 1e-7);
    assert!((base[2] - 1.50).abs() < 1e-7);
    assert!((base[3] - 45.0).abs() < 1e-5);

    // Dual2<2> exact 2-pass square IFT vs central FD.
    let h1 = 2e-7;
    let h2 = 5e-6;
    let p_s5 = eval_sq(s5 + h1, sr);
    let m_s5 = eval_sq(s5 - h1, sr);
    let p_sr = eval_sq(s5, sr + h1);
    let m_sr = eval_sq(s5, sr - h1);
    let p2_s5 = eval_sq(s5 + h2, sr);
    let m2_s5 = eval_sq(s5 - h2, sr);
    let p2_sr = eval_sq(s5, sr + h2);
    let m2_sr = eval_sq(s5, sr - h2);
    let pp = eval_sq(s5 + h2, sr + h2);
    let pm = eval_sq(s5 + h2, sr - h2);
    let mp = eval_sq(s5 - h2, sr + h2);
    let mm = eval_sq(s5 - h2, sr - h2);

    let guess_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<2>::from_value(1.05),
        Dual2::from_value(0.95),
        Dual2::from_value(1.30),
        Dual2::from_value(35.0),
        HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.008),
        },
    );
    let quotes_d2 = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: Dual2::from_value(s1),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: Dual2::variable(s5, 0),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual2::from_value(0.03),
            detachment: Dual2::from_value(0.07),
            payment_times: sched_5y.clone(),
            target_spread: Dual2::from_value(mz),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual2::from_value(0.07),
            detachment: Dual2::from_value(0.15),
            payment_times: sched_5y.clone(),
            target_spread: Dual2::variable(sr, 1),
            weight: 5.0,
        },
    ];
    let rep_d2 = calibrate_hawkes_contagion_tranches(
        &guess_d2,
        &quotes_d2,
        &HawkesDiscountCurve::FlatRate(Dual2::from_value(0.03)),
        cal_cfg,
    )
    .unwrap();
    assert!(rep_d2.max_abs_error.val() < 1e-11);
    let l_d2 = [
        rep_d2.calibrated_params.initial_intensity,
        rep_d2.calibrated_params.mean_reversion,
        rep_d2.calibrated_params.baseline.levels[0],
        rep_d2.calibrated_params.self_excitation,
    ];
    for k in 0..4 {
        let fd_0 = (p_s5[k] - m_s5[k]) / (2.0 * h1);
        let fd_1 = (p_sr[k] - m_sr[k]) / (2.0 * h1);
        let fd_00 = (p2_s5[k] - 2.0 * base[k] + m2_s5[k]) / (h2 * h2);
        let fd_11 = (p2_sr[k] - 2.0 * base[k] + m2_sr[k]) / (h2 * h2);
        let fd_01 = (pp[k] - pm[k] - mp[k] + mm[k]) / (4.0 * h2 * h2);
        assert!((l_d2[k].d1[0] - fd_0).abs() < 1e-5 * fd_0.abs().max(1.0));
        assert!((l_d2[k].d1[1] - fd_1).abs() < 1e-5 * fd_1.abs().max(1.0));
        assert!((l_d2[k].d2[0][0] - fd_00).abs() < 5e-3 * fd_00.abs().max(10.0));
        assert!((l_d2[k].d2[1][1] - fd_11).abs() < 5e-3 * fd_11.abs().max(10.0));
        assert!((l_d2[k].d2[0][1] - fd_01).abs() < 5e-3 * fd_01.abs().max(10.0));
    }

    // TapeVar reverse-mode square IFT parity.
    let _guard = TapeScope::guard_with_capacity(524_288);
    let (s5_tv, sr_tv) = TapeScope::with_active(|t| (t.input(s5), t.input(sr)));
    let guess_tv = HawkesContagionParams::self_exciting_flat(
        TapeVar::from_f64(1.05),
        TapeVar::from_f64(0.95),
        TapeVar::from_f64(1.30),
        TapeVar::from_f64(35.0),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.008),
        },
    );
    let quotes_tv = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y,
            target_spread: TapeVar::from_f64(s1),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: s5_tv,
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: TapeVar::from_f64(0.03),
            detachment: TapeVar::from_f64(0.07),
            payment_times: sched_5y.clone(),
            target_spread: TapeVar::from_f64(mz),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: TapeVar::from_f64(0.07),
            detachment: TapeVar::from_f64(0.15),
            payment_times: sched_5y,
            target_spread: sr_tv,
            weight: 5.0,
        },
    ];
    let rep_tv = calibrate_hawkes_contagion_tranches(
        &guess_tv,
        &quotes_tv,
        &HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
        cal_cfg,
    )
    .unwrap();
    let l_tv = [
        rep_tv.calibrated_params.initial_intensity,
        rep_tv.calibrated_params.mean_reversion,
        rep_tv.calibrated_params.baseline.levels[0],
        rep_tv.calibrated_params.self_excitation,
    ];
    for k in 0..4 {
        let g = TapeScope::gradient_from(l_tv[k]);
        assert!((g.gradient(s5_tv) - l_d2[k].d1[0]).abs() < 1e-10 * l_d2[k].d1[0].abs().max(1.0));
        assert!((g.gradient(sr_tv) - l_d2[k].d1[1]).abs() < 1e-10 * l_d2[k].d1[1].abs().max(1.0));
    }
}

#[test]
fn discrete_table_mc_fourier_parity_and_nonflat_discount_curve_ad() {
    let horizon = 5.0;
    let params = HawkesContagionParams {
        initial_intensity: 1.2,
        mean_reversion: 1.1,
        baseline: PiecewiseBaselineIntensity::piecewise(vec![2.5, 5.0], vec![1.0, 1.5]),
        self_excitation: 42.0,
        loss_distribution: HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.005, 0.010, 0.020],
            probabilities: vec![0.50, 0.35, 0.15],
        },
        ext_arrival_rate: 0.30,
        ext_excitation: 0.65,
        ext_shock_distribution: HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.3, 0.8],
            probabilities: vec![0.7, 0.3],
        },
    };
    let tranches = vec![(0.0, 0.04), (0.04, 0.10), (0.10, 0.25), (0.25, 1.0)];
    let mc = simulate_hawkes_contagion_mc(
        &params,
        &HawkesMcConfig {
            num_paths: 30_000,
            seed: 424242,
            horizon,
            tranches: tranches.clone(),
            kth_orders: vec![1, 5, 10],
            max_events_per_path: 200_000,
        },
    )
    .unwrap();
    let fcfg = HawkesFourierConfig::default();
    let els = hawkes_expected_tranche_losses_batch(&params, horizon, &tranches, fcfg).unwrap();
    for (i, (&el_f, &(el_mc, se_mc))) in els
        .iter()
        .zip(mc.tranche_expected_losses.iter())
        .enumerate()
    {
        assert!(
            (el_f - el_mc).abs() < 3.0 * se_mc.max(1e-5),
            "DiscreteTable tranche {i}: fourier={el_f:.6}, mc={el_mc:.6}, se={se_mc:.6}"
        );
    }

    // Non-flat DiscountFactors curve with Dual AD parity vs central FD.
    let df_times = vec![1.0, 3.0, 5.0];
    let df_vals = [0.97_f64, 0.90, 0.83];
    let sched = quarterly_schedule(5);
    let eval_df = |df5: f64| -> f64 {
        price_hawkes_cdo_tranche(
            &params,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: 0.04,
                detachment: 0.10,
                tranche_notional: 10_000_000.0,
                running_spread: 0.015,
                upfront_fraction: 0.0,
                payment_times: sched.clone(),
                accrual_fractions: Vec::new(),
                discount: HawkesDiscountCurve::DiscountFactors {
                    times: df_times.clone(),
                    discount_factors: vec![df_vals[0], df_vals[1], df5],
                },
            },
            fcfg,
        )
        .unwrap()
        .npv
    };
    let h = 1e-6;
    let fd = (eval_df(df_vals[2] + h) - eval_df(df_vals[2] - h)) / (2.0 * h);

    let p_d = HawkesContagionParams {
        initial_intensity: Dual::<1>::from_value(1.2),
        mean_reversion: Dual::from_value(1.1),
        baseline: PiecewiseBaselineIntensity::piecewise(
            vec![2.5, 5.0],
            vec![Dual::from_value(1.0), Dual::from_value(1.5)],
        ),
        self_excitation: Dual::from_value(42.0),
        loss_distribution: HawkesJumpDistribution::DiscreteTable {
            losses: vec![
                Dual::from_value(0.005),
                Dual::from_value(0.010),
                Dual::from_value(0.020),
            ],
            probabilities: vec![
                Dual::from_value(0.50),
                Dual::from_value(0.35),
                Dual::from_value(0.15),
            ],
        },
        ext_arrival_rate: Dual::from_value(0.30),
        ext_excitation: Dual::from_value(0.65),
        ext_shock_distribution: HawkesJumpDistribution::DiscreteTable {
            losses: vec![Dual::from_value(0.3), Dual::from_value(0.8)],
            probabilities: vec![Dual::from_value(0.7), Dual::from_value(0.3)],
        },
    };
    let rep_d = price_hawkes_cdo_tranche(
        &p_d,
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            attachment: Dual::from_value(0.04),
            detachment: Dual::from_value(0.10),
            tranche_notional: Dual::from_value(10_000_000.0),
            running_spread: Dual::from_value(0.015),
            upfront_fraction: Dual::zero(),
            payment_times: sched,
            accrual_fractions: Vec::new(),
            discount: HawkesDiscountCurve::DiscountFactors {
                times: df_times,
                discount_factors: vec![
                    Dual::from_value(df_vals[0]),
                    Dual::from_value(df_vals[1]),
                    Dual::variable(df_vals[2], 0),
                ],
            },
        },
        fcfg,
    )
    .unwrap();
    assert!((rep_d.npv.d[0] - fd).abs() < 1e-6 * fd.abs().max(1.0));
}

#[test]
fn damped_cos_small_expected_defaults_conditional_domain_accuracy() {
    let horizon = 0.10;
    let lambda_tot = 0.01 * horizon; // 0.001
    let tranche = [(0.23, 0.24)];

    let base_params = |dist: HawkesJumpDistribution<f64>| {
        HawkesContagionParams::self_exciting_flat(0.01, 1.0, 0.01, 0.0, dist)
    };

    // 1. DiscreteTable & Fixed (forced DampedCos) with single jump 0.40 > max_strike = 0.24.
    let exact_atom = exact_compound_poisson_fixed_el(lambda_tot, 0.40, 0.23, 0.24);
    for damping_alpha in [None, Some(0.2)] {
        let cfg_auto = HawkesFourierConfig {
            damping_alpha,
            ..HawkesFourierConfig::default()
        };
        let p_disc = base_params(HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.40],
            probabilities: vec![1.0],
        });
        let el_disc =
            hawkes_expected_tranche_losses_batch(&p_disc, horizon, &tranche, cfg_auto).unwrap()[0];
        let rel_disc = (el_disc - exact_atom).abs() / exact_atom;
        assert!(
            rel_disc < 1e-4,
            "DiscreteTable small-Lambda COS error (alpha={damping_alpha:?}): got {el_disc:.10e}, exact {exact_atom:.10e}, rel={rel_disc:.3e}"
        );

        let cfg_cos = HawkesFourierConfig {
            method: HawkesInversionMethod::DampedCos,
            damping_alpha,
            ..HawkesFourierConfig::default()
        };
        let p_fix = base_params(HawkesJumpDistribution::Fixed { loss: 0.40 });
        let el_fix =
            hawkes_expected_tranche_losses_batch(&p_fix, horizon, &tranche, cfg_cos).unwrap()[0];
        let rel_fix = (el_fix - exact_atom).abs() / exact_atom;
        assert!(
            rel_fix < 1e-4,
            "Fixed forced DampedCos small-Lambda error (alpha={damping_alpha:?}): got {el_fix:.10e}, exact {exact_atom:.10e}, rel={rel_fix:.3e}"
        );
    }

    // 2. Continuous Gamma(shape=3, scale=0.10) at small Lambda under default and small alpha.
    let exact_gam = (0.24 - 0.23) + exact_compound_poisson_gamma_put(lambda_tot, 3, 0.10, 0.23)
        - exact_compound_poisson_gamma_put(lambda_tot, 3, 0.10, 0.24);
    let p_gam = base_params(HawkesJumpDistribution::Gamma {
        shape: 3.0,
        scale: 0.10,
    });
    for damping_alpha in [None, Some(0.2)] {
        let cfg = HawkesFourierConfig {
            damping_alpha,
            ..HawkesFourierConfig::default()
        };
        let el_gam =
            hawkes_expected_tranche_losses_batch(&p_gam, horizon, &tranche, cfg).unwrap()[0];
        let rel_gam = (el_gam - exact_gam).abs() / exact_gam;
        assert!(
            rel_gam < 1e-4,
            "Gamma(3, 0.10) small-Lambda COS error (alpha={damping_alpha:?}): got {el_gam:.10e}, exact {exact_gam:.10e}, rel={rel_gam:.3e}"
        );
    }
}

/// Exact Poisson tail P(N < k) via regularized upper incomplete gamma Q(k, mu) = 1 - P(k, mu).
fn poisson_cdf_lt(mu: f64, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    if mu <= 0.0 {
        return 1.0;
    }
    // Log-space stable sum around mode floor(mu) for arbitrary mu up to ~1e5.
    let mut log_p = -mu;
    let mut sum = if k > 0 { log_p.exp() } else { 0.0 };
    if mu < 600.0 {
        for n in 1..k {
            log_p += mu.ln() - (n as f64).ln();
            sum += log_p.exp();
        }
        return sum.clamp(0.0, 1.0);
    }
    // For larger mu, evaluate log-factorial via Stirling/Lanczos around the mean.
    let z = (k as f64 - 0.5 - mu) / mu.sqrt();
    0.5 * (1.0 + ql_math::erf(z / std::f64::consts::SQRT_2))
}

#[test]
fn count_fft_large_granular_pool_rare_macro_shock_and_oversized_guard() {
    let fcfg = HawkesFourierConfig::default();
    let sched_5y = quarterly_schedule(5);
    let discount = HawkesDiscountCurve::FlatRate(0.03);

    // 1. Granular 5Y ABS pool (E[N_5] = 25,000 > 16,384) stays monotone and accurate across all dates.
    let p_gran = HawkesContagionParams::self_exciting_flat(
        5_000.0,
        1.0,
        5_000.0,
        0.0,
        HawkesJumpDistribution::Fixed { loss: 6e-6 },
    );
    let rep_gran = price_hawkes_cdo_tranche(
        &p_gran,
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            attachment: 0.05,
            detachment: 0.10,
            tranche_notional: 10_000_000.0,
            running_spread: 0.01,
            upfront_fraction: 0.0,
            payment_times: sched_5y.clone(),
            accrual_fractions: Vec::new(),
            discount: discount.clone(),
        },
        fcfg,
    )
    .unwrap();
    let curve = &rep_gran.expected_portfolio_tranche_loss_curve;
    assert_eq!(curve.len(), 20);
    assert!(
        curve.windows(2).all(|w| w[1] >= w[0] - 1e-12),
        "granular ABS tranche EL curve must be monotone non-decreasing: {curve:?}"
    );
    // At t = 3.25 (idx 12), E[L] = 0.0975 => EL([0.05, 0.10]) ~ 0.0475; at t = 3.50 (idx 13), E[L] = 0.105 => EL ~ 0.0500.
    assert!((curve[12] - 0.0475).abs() < 5e-4, "t=3.25 EL={}", curve[12]);
    assert!((curve[13] - 0.0500).abs() < 1e-4, "t=3.50 EL={}", curve[13]);
    assert!(rep_gran.fair_tranche_spread > 0.0);

    // 2. Ultra-granular pool exceeding the 65,536 count-FFT cap automatically falls back to DampedCos.
    let p_ultra = HawkesContagionParams::self_exciting_flat(
        15_000.0,
        1.0,
        15_000.0,
        0.0,
        HawkesJumpDistribution::Fixed { loss: 2e-6 },
    );
    let rep_ultra = price_hawkes_cdo_tranche(
        &p_ultra,
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            attachment: 0.05,
            detachment: 0.10,
            tranche_notional: 10_000_000.0,
            running_spread: 0.01,
            upfront_fraction: 0.0,
            payment_times: sched_5y.clone(),
            accrual_fractions: Vec::new(),
            discount: discount.clone(),
        },
        fcfg,
    )
    .unwrap();
    let ucurve = &rep_ultra.expected_portfolio_tranche_loss_curve;
    assert!(
        ucurve.windows(2).all(|w| w[1] >= w[0] - 1e-8),
        "ultra-granular DampedCos fallback EL curve must remain monotone: {ucurve:?}"
    );
    assert!(
        (ucurve[12] - 0.0475).abs() < 5e-4,
        "ultra t=3.25 EL={}",
        ucurve[12]
    );
    assert!(
        (ucurve[13] - 0.0500).abs() < 1e-4,
        "ultra t=3.50 EL={}",
        ucurve[13]
    );

    // 3. k = 5,000 k-th-to-default on E[N_5] = 25,000 has monotone survival curve without wrap-around.
    let rep_k5000 = price_hawkes_kth_to_default(
        &p_gran,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 5_000,
            notional: 10_000_000.0,
            recovery_rate: 0.40,
            running_spread: 0.01,
            payment_times: sched_5y.clone(),
            accrual_fractions: Vec::new(),
            discount: discount.clone(),
        },
        fcfg,
    )
    .unwrap();
    assert!(
        rep_k5000
            .survival_curve
            .windows(2)
            .all(|w| w[1] <= w[0] + 1e-12),
        "k=5000 survival curve must be monotone non-increasing: {:?}",
        rep_k5000.survival_curve
    );
    assert!(rep_k5000.survival_curve[1] > 0.999);
    assert!(rep_k5000.survival_curve[7] < 1e-10);
    assert!(rep_k5000.survival_curve[15] < 1e-10);
    assert!(rep_k5000.fair_spread > 0.0);

    // 4. Rare Dassios-Zhao macro shock (rho_ext = 0.002, delta_ext = 600, T = 1.0): exact k=120 survival (< 1e-6).
    let p_macro = HawkesContagionParams {
        initial_intensity: 0.5,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(0.5),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.01 },
        ext_arrival_rate: 0.002,
        ext_excitation: 600.0,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };
    let rep_macro = price_hawkes_kth_to_default(
        &p_macro,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 120,
            notional: 1.0,
            recovery_rate: 0.40,
            running_spread: 0.01,
            payment_times: vec![1.0],
            accrual_fractions: Vec::new(),
            discount,
        },
        fcfg,
    )
    .unwrap();
    // Exact reference via conditioning on the number of exogenous shocks M_1 ~ Poisson(0.002):
    // M_1 = 0 -> Lambda = 0.5; M_1 = 1 at U ~ Uniform(0,1) -> Lambda(U) = 0.5 + 600*(1 - exp(-(1 - U))).
    let gl = ql_math::quadrature::gauss_legendre(32);
    let mut q1_cond = 0.0;
    for (&nx, &nw) in gl.nodes().iter().zip(gl.weights().iter()) {
        let u = 0.5 * (1.0 + nx);
        let lam_tot = 0.5 + 600.0 * (1.0 - (-(1.0 - u)).exp());
        q1_cond += 0.5 * nw * poisson_cdf_lt(lam_tot, 120);
    }
    let mut q2_cond = 0.0;
    for (&nx1, &nw1) in gl.nodes().iter().zip(gl.weights().iter()) {
        let u1 = 0.5 * (1.0 + nx1);
        let a1 = 600.0 * (1.0 - (-(1.0 - u1)).exp());
        for (&nx2, &nw2) in gl.nodes().iter().zip(gl.weights().iter()) {
            let u2 = 0.5 * (1.0 + nx2);
            let lam_tot = 0.5 + a1 + 600.0 * (1.0 - (-(1.0 - u2)).exp());
            q2_cond += 0.25 * nw1 * nw2 * poisson_cdf_lt(lam_tot, 120);
        }
    }
    let p_m0 = (-0.002_f64).exp();
    let p_m1 = p_m0 * 0.002;
    let p_m2 = p_m1 * 0.001;
    let exact_surv_120 = p_m0 * poisson_cdf_lt(0.5, 120) + p_m1 * q1_cond + p_m2 * q2_cond;
    let exact_def_120 = 1.0 - exact_surv_120;
    let got_def_120 = 1.0 - rep_macro.survival_curve[0];
    assert!(
        (got_def_120 - exact_def_120).abs() < 1e-6,
        "rare macro shock 120-th default prob mismatch: got {got_def_120:.8e}, exact {exact_def_120:.8e}"
    );

    // 5. Oversized max_count and oversized expected-count FFT requests return InvalidInput with 0 tape leak.
    let _guard = TapeScope::guard_with_capacity(65_536);
    let len0 = TapeScope::with_active(|t| t.len());
    let p_tv = HawkesContagionParams::self_exciting_flat(
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(1.0),
        TapeVar::zero(),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.01),
        },
    );
    assert!(matches!(
        hawkes_default_count_pmf(&p_tv, 1.0, 70_000, fcfg),
        Err(HawkesContagionError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);

    let p_huge_tv = HawkesContagionParams::self_exciting_flat(
        TapeVar::from_f64(20_000.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(20_000.0),
        TapeVar::zero(),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(1e-6),
        },
    );
    assert!(matches!(
        hawkes_default_count_pmf(&p_huge_tv, 5.0, 100, fcfg),
        Err(HawkesContagionError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
    assert!(matches!(
        price_hawkes_kth_to_default(
            &p_huge_tv,
            &HawkesKthToDefaultSpec {
                side: ProtectionSide::Buyer,
                default_order_k: 100,
                notional: TapeVar::one(),
                recovery_rate: TapeVar::from_f64(0.4),
                running_spread: TapeVar::from_f64(0.01),
                payment_times: sched_5y.clone(),
                accrual_fractions: Vec::new(),
                discount: HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
            },
            fcfg,
        ),
        Err(HawkesContagionError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
    assert!(matches!(
        price_hawkes_kth_to_default(
            &p_tv,
            &HawkesKthToDefaultSpec {
                side: ProtectionSide::Buyer,
                default_order_k: usize::MAX,
                notional: TapeVar::one(),
                recovery_rate: TapeVar::from_f64(0.4),
                running_spread: TapeVar::from_f64(0.01),
                payment_times: sched_5y,
                accrual_fractions: Vec::new(),
                discount: HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
            },
            fcfg,
        ),
        Err(HawkesContagionError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
}

#[test]
fn calibration_strict_convergence_and_centered_primal_ift_parity() {
    let fcfg = HawkesFourierConfig::default();
    let sched_1y = quarterly_schedule(1);
    let sched_5y = quarterly_schedule(5);
    let discount_f64 = HawkesDiscountCurve::FlatRate(0.03);

    let true_p = HawkesContagionParams::self_exciting_flat(
        0.85,
        1.10,
        1.50,
        45.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );
    let price_par = |ka: f64, kd: f64, sched: &[f64]| -> f64 {
        price_hawkes_cdo_tranche(
            &true_p,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: ka,
                detachment: kd,
                tranche_notional: 1.0,
                running_spread: 0.0,
                upfront_fraction: 0.0,
                payment_times: sched.to_vec(),
                accrual_fractions: Vec::new(),
                discount: discount_f64.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_tranche_spread
    };
    let s1 = price_par(0.0, 1.0, &sched_1y);
    let s5 = price_par(0.0, 1.0, &sched_5y);
    let mz = price_par(0.03, 0.07, &sched_5y);
    let sr = price_par(0.07, 0.15, &sched_5y);

    let quotes_f64 = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: s1,
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: s5,
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.03,
            detachment: 0.07,
            payment_times: sched_5y.clone(),
            target_spread: mz,
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.07,
            detachment: 0.15,
            payment_times: sched_5y.clone(),
            target_spread: sr,
            weight: 5.0,
        },
    ];
    let far_guess = HawkesContagionParams::self_exciting_flat(
        2.50,
        0.55,
        0.60,
        10.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );

    // 1. max_iterations = 1 from a displaced initial guess must return ConvergenceFailure (with 0 tape leak).
    let cfg_1iter = HawkesCalibrationConfig {
        max_iterations: 1,
        ..HawkesCalibrationConfig::default()
    };
    assert!(matches!(
        calibrate_hawkes_contagion_tranches(&far_guess, &quotes_f64, &discount_f64, cfg_1iter),
        Err(HawkesContagionError::ConvergenceFailure(_))
    ));
    {
        let _guard = TapeScope::guard_with_capacity(262_144);
        let s5_tv = TapeScope::with_active(|t| t.input(s5));
        let len0 = TapeScope::with_active(|t| t.len());
        let far_tv = HawkesContagionParams::self_exciting_flat(
            TapeVar::from_f64(2.50),
            TapeVar::from_f64(0.55),
            TapeVar::from_f64(0.60),
            TapeVar::from_f64(10.0),
            HawkesJumpDistribution::Fixed {
                loss: TapeVar::from_f64(0.008),
            },
        );
        let q_tv = vec![
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_1y.clone(),
                target_spread: TapeVar::from_f64(s1),
                weight: 20.0,
            },
            HawkesCalibrationQuote::IndexParSpread {
                payment_times: sched_5y.clone(),
                target_spread: s5_tv,
                weight: 20.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: TapeVar::from_f64(0.03),
                detachment: TapeVar::from_f64(0.07),
                payment_times: sched_5y.clone(),
                target_spread: TapeVar::from_f64(mz),
                weight: 2.0,
            },
            HawkesCalibrationQuote::TrancheParSpread {
                attachment: TapeVar::from_f64(0.07),
                detachment: TapeVar::from_f64(0.15),
                payment_times: sched_5y.clone(),
                target_spread: TapeVar::from_f64(sr),
                weight: 5.0,
            },
        ];
        assert!(matches!(
            calibrate_hawkes_contagion_tranches(
                &far_tv,
                &q_tv,
                &HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
                cfg_1iter,
            ),
            Err(HawkesContagionError::ConvergenceFailure(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), len0);
    }

    // 2. Incompatible (arbitrage-violating) square quotes where senior spread exceeds mezzanine spread
    //    must fail with ConvergenceFailure rather than accepting a partial polish reduction.
    let incompatible_quotes = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: s1,
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: s5,
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.03,
            detachment: 0.07,
            payment_times: sched_5y.clone(),
            target_spread: 0.001,
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.07,
            detachment: 0.15,
            payment_times: sched_5y.clone(),
            target_spread: 0.15,
            weight: 5.0,
        },
    ];
    assert!(matches!(
        calibrate_hawkes_contagion_tranches(
            &far_guess,
            &incompatible_quotes,
            &discount_f64,
            HawkesCalibrationConfig {
                max_iterations: 10,
                ..HawkesCalibrationConfig::default()
            },
        ),
        Err(HawkesContagionError::ConvergenceFailure(_))
    ));

    // 3. Loose-tolerance calibration preserves bit-for-bit primal parity across f64, Dual, Dual2, and TapeVar.
    let loose_cfg = HawkesCalibrationConfig {
        residual_tol: 1e-4,
        grad_tol: 1e-4,
        ..HawkesCalibrationConfig::default()
    };
    let guess_f64 = HawkesContagionParams::self_exciting_flat(
        1.05,
        0.95,
        1.30,
        35.0,
        HawkesJumpDistribution::Fixed { loss: 0.008 },
    );
    let rep_f64 =
        calibrate_hawkes_contagion_tranches(&guess_f64, &quotes_f64, &discount_f64, loose_cfg)
            .unwrap();

    let guess_d1 = HawkesContagionParams::self_exciting_flat(
        Dual::<2>::from_value(1.05),
        Dual::from_value(0.95),
        Dual::from_value(1.30),
        Dual::from_value(35.0),
        HawkesJumpDistribution::Fixed {
            loss: Dual::from_value(0.008),
        },
    );
    let quotes_d1 = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: Dual::from_value(s1),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: Dual::variable(s5, 0),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual::from_value(0.03),
            detachment: Dual::from_value(0.07),
            payment_times: sched_5y.clone(),
            target_spread: Dual::from_value(mz),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual::from_value(0.07),
            detachment: Dual::from_value(0.15),
            payment_times: sched_5y.clone(),
            target_spread: Dual::variable(sr, 1),
            weight: 5.0,
        },
    ];
    let rep_d1 = calibrate_hawkes_contagion_tranches(
        &guess_d1,
        &quotes_d1,
        &HawkesDiscountCurve::FlatRate(Dual::from_value(0.03)),
        loose_cfg,
    )
    .unwrap();

    let guess_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<2>::from_value(1.05),
        Dual2::from_value(0.95),
        Dual2::from_value(1.30),
        Dual2::from_value(35.0),
        HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.008),
        },
    );
    let quotes_d2 = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: Dual2::from_value(s1),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: Dual2::variable(s5, 0),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual2::from_value(0.03),
            detachment: Dual2::from_value(0.07),
            payment_times: sched_5y.clone(),
            target_spread: Dual2::from_value(mz),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: Dual2::from_value(0.07),
            detachment: Dual2::from_value(0.15),
            payment_times: sched_5y.clone(),
            target_spread: Dual2::variable(sr, 1),
            weight: 5.0,
        },
    ];
    let rep_d2 = calibrate_hawkes_contagion_tranches(
        &guess_d2,
        &quotes_d2,
        &HawkesDiscountCurve::FlatRate(Dual2::from_value(0.03)),
        loose_cfg,
    )
    .unwrap();

    let p_f = [
        rep_f64.calibrated_params.initial_intensity,
        rep_f64.calibrated_params.mean_reversion,
        rep_f64.calibrated_params.baseline.levels[0],
        rep_f64.calibrated_params.self_excitation,
    ];
    let p_1 = [
        rep_d1.calibrated_params.initial_intensity,
        rep_d1.calibrated_params.mean_reversion,
        rep_d1.calibrated_params.baseline.levels[0],
        rep_d1.calibrated_params.self_excitation,
    ];
    let p_2 = [
        rep_d2.calibrated_params.initial_intensity,
        rep_d2.calibrated_params.mean_reversion,
        rep_d2.calibrated_params.baseline.levels[0],
        rep_d2.calibrated_params.self_excitation,
    ];
    for k in 0..4 {
        assert_eq!(
            p_1[k].val(),
            p_f[k],
            "Dual primal must match f64 bit-for-bit at param {k}"
        );
        assert_eq!(
            p_2[k].val(),
            p_f[k],
            "Dual2 primal must match f64 bit-for-bit at param {k}"
        );
        assert!((p_1[k].d[0] - p_2[k].d1[0]).abs() < 1e-10 * p_2[k].d1[0].abs().max(1.0));
        assert!((p_1[k].d[1] - p_2[k].d1[1]).abs() < 1e-10 * p_2[k].d1[1].abs().max(1.0));
    }

    let _guard = TapeScope::guard_with_capacity(524_288);
    let (s5_tv, sr_tv) = TapeScope::with_active(|t| (t.input(s5), t.input(sr)));
    let guess_tv = HawkesContagionParams::self_exciting_flat(
        TapeVar::from_f64(1.05),
        TapeVar::from_f64(0.95),
        TapeVar::from_f64(1.30),
        TapeVar::from_f64(35.0),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.008),
        },
    );
    let quotes_tv = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y,
            target_spread: TapeVar::from_f64(s1),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_5y.clone(),
            target_spread: s5_tv,
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: TapeVar::from_f64(0.03),
            detachment: TapeVar::from_f64(0.07),
            payment_times: sched_5y.clone(),
            target_spread: TapeVar::from_f64(mz),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: TapeVar::from_f64(0.07),
            detachment: TapeVar::from_f64(0.15),
            payment_times: sched_5y,
            target_spread: sr_tv,
            weight: 5.0,
        },
    ];
    let rep_tv = calibrate_hawkes_contagion_tranches(
        &guess_tv,
        &quotes_tv,
        &HawkesDiscountCurve::FlatRate(TapeVar::from_f64(0.03)),
        loose_cfg,
    )
    .unwrap();
    let p_tv = [
        rep_tv.calibrated_params.initial_intensity,
        rep_tv.calibrated_params.mean_reversion,
        rep_tv.calibrated_params.baseline.levels[0],
        rep_tv.calibrated_params.self_excitation,
    ];
    for k in 0..4 {
        assert_eq!(
            p_tv[k].val(),
            p_f[k],
            "TapeVar primal must match f64 bit-for-bit at param {k}"
        );
        let g = TapeScope::gradient_from(p_tv[k]);
        assert!((g.gradient(s5_tv) - p_1[k].d[0]).abs() < 1e-10 * p_1[k].d[0].abs().max(1.0));
        assert!((g.gradient(sr_tv) - p_1[k].d[1]).abs() < 1e-10 * p_1[k].d[1].abs().max(1.0));
    }
}

#[test]
fn zero_default_prob_fast_mean_reversion_and_terminal_strip_guard() {
    // 1. Fast mean-reversion boundary layer in zero-default probability p0(T) with exogenous shocks.
    let kappa = 20.0_f64;
    let horizon = 10.0_f64;
    let rho_ext = 2.0_f64;
    let delta_ext = 5.0_f64;
    let lam0 = 0.05_f64;
    let theta = 0.05_f64;

    let params = HawkesContagionParams {
        initial_intensity: lam0,
        mean_reversion: kappa,
        baseline: PiecewiseBaselineIntensity::constant(theta),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.01 },
        ext_arrival_rate: rho_ext,
        ext_excitation: delta_ext,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };

    // Exact reference via fine 1000-panel 16-point composite Gauss-Legendre integration of A_ext(T).
    let gl = ql_math::quadrature::gauss_legendre(16);
    let n_ref = 1_000usize;
    let dt = horizon / n_ref as f64;
    let mut a_ext_ref = 0.0;
    for s in 0..n_ref {
        let mid = (s as f64 + 0.5) * dt;
        let half = 0.5 * dt;
        for (&nx, &nw) in gl.nodes().iter().zip(gl.weights().iter()) {
            let tau = mid + half * nx;
            let b0 = (-kappa * tau).exp_m1() / kappa;
            a_ext_ref += rho_ext * ((delta_ext * b0).exp() - 1.0) * nw * half;
        }
    }
    let b0_t = (-kappa * horizon).exp_m1() / kappa;
    let ib0_t = -(horizon + b0_t) / kappa;
    let exact_p0 = (kappa * theta * ib0_t + a_ext_ref + b0_t * lam0).exp();

    // Two equal constituents have Z_0 + Z_1 = 1, so pairwise_joint_survival[0][1] invokes
    // zero_default_probs_multi directly on the single horizon [0, 10.0].
    let thin = thin_hawkes_to_constituents(
        &params,
        &HawkesConstituentThinningSpec {
            constituent_weights: vec![1.0, 1.0],
            horizon,
            payment_times: Vec::new(),
            recovery_rate: 0.40,
            discount: HawkesDiscountCurve::FlatRate(0.03),
        },
        HawkesRiccatiConfig::default(),
    )
    .unwrap();
    let p0_thin = thin.pairwise_joint_survival[0][1];
    assert!(
        (p0_thin - exact_p0).abs() < 1e-11,
        "fast mean-reversion p0(T) mismatch: got {p0_thin:.14e}, exact {exact_p0:.14e}"
    );

    // 2. Non-FSAL Cash-Karp RK45 terminal-step strip re-check rejects strip crossing even under loose tolerances
    //    and rolls back any active reverse-mode tape cleanly.
    let _guard = TapeScope::guard_with_capacity(65_536);
    let u_tv = TapeScope::with_active(|t| t.input(9.95));
    let len0 = TapeScope::with_active(|t| t.len());
    let p_exp = HawkesContagionParams::self_exciting_flat(
        TapeVar::one(),
        TapeVar::one(),
        TapeVar::one(),
        TapeVar::from_f64(0.5),
        HawkesJumpDistribution::Exponential {
            mean: TapeVar::from_f64(0.1),
        },
    );
    let loose_ric = HawkesRiccatiConfig {
        rtol: 1e-1,
        atol: 1e-1,
        min_steps_per_panel: 1,
        max_steps_per_panel: 64,
        enforce_subcritical: true,
    };
    let err = hawkes_joint_laplace_transform(
        &p_exp,
        0.001,
        HawkesComplex::from_real(u_tv),
        HawkesComplex::from_f64(0.0, 0.0),
        HawkesComplex::from_f64(0.0, 0.0),
        loose_ric,
    );
    assert!(
        matches!(err, Err(HawkesContagionError::ExplosionOrStripBreach(_))),
        "terminal RK45 strip crossing must return ExplosionOrStripBreach, got {err:?}"
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
}

/// Cancellation-free exact Compound Poisson(Lambda) + Gamma(shape, beta) tranche expected loss.
fn exact_cp_gamma_real_tranche(lambda_tot: f64, shape: f64, beta: f64, ka: f64, kd: f64) -> f64 {
    let mut p_n = (-lambda_tot).exp();
    let mut total = 0.0;
    let (xa, xd) = (ka / beta, kd / beta);
    for n in 1..=200 {
        p_n *= lambda_tot / n as f64;
        if p_n < 1e-18 && n as f64 > lambda_tot + 30.0 {
            break;
        }
        let a = n as f64 * shape;
        let qa = ql_math::incomplete_gamma_q(a, xa);
        let qd = ql_math::incomplete_gamma_q(a, xd);
        let pa1 = ql_math::incomplete_gamma_p(a + 1.0, xa);
        let pd1 = ql_math::incomplete_gamma_p(a + 1.0, xd);
        total += p_n * (kd * qd - ka * qa + a * beta * (pd1 - pa1));
    }
    total
}

#[test]
fn small_shape_gamma_damped_cos_accuracy_and_ad() {
    let horizon = 0.10;
    let lambda_tot = 0.01 * horizon; // 0.001
    let tranche = [(0.23, 0.24)];

    // 1. Small-shape Gamma(0.001, 0.30) and Gamma(0.01, 0.30) under default HawkesFourierConfig.
    for &(shape, scale, alpha_opt) in &[
        (0.001, 0.30, None),
        (0.01, 0.30, None),
        (0.001, 0.40, Some(0.1)),
        (0.10, 0.30, None),
    ] {
        let exact = exact_cp_gamma_real_tranche(lambda_tot, shape, scale, 0.23, 0.24);
        let p = HawkesContagionParams::self_exciting_flat(
            0.01,
            1.0,
            0.01,
            0.0,
            HawkesJumpDistribution::Gamma { shape, scale },
        );
        let cfg = HawkesFourierConfig {
            damping_alpha: alpha_opt,
            ..HawkesFourierConfig::default()
        };
        let el = hawkes_expected_tranche_losses_batch(&p, horizon, &tranche, cfg).unwrap()[0];
        let rel = (el - exact).abs() / exact;
        assert!(
            el > 0.0 && rel < 1e-4,
            "Gamma({shape}, {scale}) alpha={alpha_opt:?}: got {el:.10e}, exact {exact:.10e}, rel={rel:.3e}"
        );
    }

    // Also verify high-cos-terms domain stability on Gamma(0.001, 0.40) with damping_alpha = Some(0.1).
    let exact_wrap = exact_cp_gamma_real_tranche(lambda_tot, 0.001, 0.40, 0.23, 0.24);
    let p_wrap = HawkesContagionParams::self_exciting_flat(
        0.01,
        1.0,
        0.01,
        0.0,
        HawkesJumpDistribution::Gamma {
            shape: 0.001,
            scale: 0.40,
        },
    );
    let el_4096 = hawkes_expected_tranche_losses_batch(
        &p_wrap,
        horizon,
        &tranche,
        HawkesFourierConfig {
            cos_terms: 4096,
            damping_alpha: Some(0.1),
            ..HawkesFourierConfig::default()
        },
    )
    .unwrap()[0];
    assert!(
        (el_4096 - exact_wrap).abs() / exact_wrap < 1e-4,
        "Gamma(0.001, 0.40) N=4096 mismatch: got {el_4096:.10e}, exact {exact_wrap:.10e}"
    );

    // 2. Moderate expected-default count (Lambda = 2.0) and active self-excitation conservation.
    let p_mod = HawkesContagionParams::self_exciting_flat(
        2.0,
        1.0,
        2.0,
        0.0,
        HawkesJumpDistribution::Gamma {
            shape: 0.001,
            scale: 0.30,
        },
    );
    let el_mod =
        hawkes_expected_tranche_losses_batch(&p_mod, 1.0, &tranche, HawkesFourierConfig::default())
            .unwrap()[0];
    let ex_mod = exact_cp_gamma_real_tranche(2.0, 0.001, 0.30, 0.23, 0.24);
    assert!(
        (el_mod - ex_mod).abs() / ex_mod < 1e-3,
        "Gamma(0.001, 0.30) Lambda=2 mismatch: got {el_mod:.10e}, exact {ex_mod:.10e}"
    );

    let p_se = HawkesContagionParams::self_exciting_flat(
        0.5,
        1.0,
        0.5,
        200.0, // branching ratio = 200 * 0.001 * 0.30 = 0.06
        HawkesJumpDistribution::Gamma {
            shape: 0.001,
            scale: 0.30,
        },
    );
    let part = [(0.0, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 1.0)];
    let part_els =
        hawkes_expected_tranche_losses_batch(&p_se, 1.0, &part, HawkesFourierConfig::default())
            .unwrap();
    let capped =
        hawkes_expected_capped_portfolio_loss(&p_se, 1.0, HawkesFourierConfig::default()).unwrap();
    assert!(part_els.iter().all(|&x| x > 0.0));
    assert!((part_els.iter().sum::<f64>() - capped).abs() < 1e-13);

    // 3. Exact Dual, Dual2, and TapeVar AD w.r.t. (shape, scale, lambda_0) on Gamma(0.01, 0.30).
    let cfg = HawkesFourierConfig::default();
    let (sh0, sc0, lam0) = (0.01_f64, 0.30_f64, 0.01_f64);
    let eval_f64 = |sh: f64, sc: f64, lam: f64| -> f64 {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::Gamma {
                shape: sh,
                scale: sc,
            },
        );
        hawkes_expected_tranche_losses_batch(&p, horizon, &tranche, cfg).unwrap()[0]
    };
    let base = eval_f64(sh0, sc0, lam0);
    let (h_sh, h_sc, h_lam) = (1e-5, 1e-4, 1e-5);
    let (h2_sh, h2_sc) = (5e-4, 2e-3);
    let fd_sh = (eval_f64(sh0 + h_sh, sc0, lam0) - eval_f64(sh0 - h_sh, sc0, lam0)) / (2.0 * h_sh);
    let fd_sc = (eval_f64(sh0, sc0 + h_sc, lam0) - eval_f64(sh0, sc0 - h_sc, lam0)) / (2.0 * h_sc);
    let fd_lam =
        (eval_f64(sh0, sc0, lam0 + h_lam) - eval_f64(sh0, sc0, lam0 - h_lam)) / (2.0 * h_lam);
    let fd2_sh = (eval_f64(sh0 + h2_sh, sc0, lam0) - 2.0 * base + eval_f64(sh0 - h2_sh, sc0, lam0))
        / (h2_sh * h2_sh);
    let fd2_sc = (eval_f64(sh0, sc0 + h2_sc, lam0) - 2.0 * base + eval_f64(sh0, sc0 - h2_sc, lam0))
        / (h2_sc * h2_sc);
    let fd2_sh_sc = (eval_f64(sh0 + h2_sh, sc0 + h2_sc, lam0)
        - eval_f64(sh0 + h2_sh, sc0 - h2_sc, lam0)
        - eval_f64(sh0 - h2_sh, sc0 + h2_sc, lam0)
        + eval_f64(sh0 - h2_sh, sc0 - h2_sc, lam0))
        / (4.0 * h2_sh * h2_sc);

    let p_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<3>::variable(lam0, 2),
        Dual2::one(),
        Dual2::variable(lam0, 2),
        Dual2::zero(),
        HawkesJumpDistribution::Gamma {
            shape: Dual2::variable(sh0, 0),
            scale: Dual2::variable(sc0, 1),
        },
    );
    let el_d2 = hawkes_expected_tranche_losses_batch(
        &p_d2,
        horizon,
        &[(Dual2::from_value(0.23), Dual2::from_value(0.24))],
        cfg,
    )
    .unwrap()[0];
    let exact_fd_sh = (exact_cp_gamma_real_tranche(lambda_tot, sh0 + h_sh, sc0, 0.23, 0.24)
        - exact_cp_gamma_real_tranche(lambda_tot, sh0 - h_sh, sc0, 0.23, 0.24))
        / (2.0 * h_sh);
    let exact_fd_sc = (exact_cp_gamma_real_tranche(lambda_tot, sh0, sc0 + h_sc, 0.23, 0.24)
        - exact_cp_gamma_real_tranche(lambda_tot, sh0, sc0 - h_sc, 0.23, 0.24))
        / (2.0 * h_sc);
    let exact_fd_lam =
        (exact_cp_gamma_real_tranche((lam0 + h_lam) * horizon, sh0, sc0, 0.23, 0.24)
            - exact_cp_gamma_real_tranche((lam0 - h_lam) * horizon, sh0, sc0, 0.23, 0.24))
            / (2.0 * h_lam);
    let exact_base = exact_cp_gamma_real_tranche(lambda_tot, sh0, sc0, 0.23, 0.24);
    let exact_fd2_sh = (exact_cp_gamma_real_tranche(lambda_tot, sh0 + h2_sh, sc0, 0.23, 0.24)
        - 2.0 * exact_base
        + exact_cp_gamma_real_tranche(lambda_tot, sh0 - h2_sh, sc0, 0.23, 0.24))
        / (h2_sh * h2_sh);
    let exact_fd2_sc = (exact_cp_gamma_real_tranche(lambda_tot, sh0, sc0 + h2_sc, 0.23, 0.24)
        - 2.0 * exact_base
        + exact_cp_gamma_real_tranche(lambda_tot, sh0, sc0 - h2_sc, 0.23, 0.24))
        / (h2_sc * h2_sc);
    let exact_fd2_sh_sc =
        (exact_cp_gamma_real_tranche(lambda_tot, sh0 + h2_sh, sc0 + h2_sc, 0.23, 0.24)
            - exact_cp_gamma_real_tranche(lambda_tot, sh0 + h2_sh, sc0 - h2_sc, 0.23, 0.24)
            - exact_cp_gamma_real_tranche(lambda_tot, sh0 - h2_sh, sc0 + h2_sc, 0.23, 0.24)
            + exact_cp_gamma_real_tranche(lambda_tot, sh0 - h2_sh, sc0 - h2_sc, 0.23, 0.24))
            / (4.0 * h2_sh * h2_sc);

    assert!(
        (el_d2.d1[0] - fd_sh).abs() < 1e-5 * fd_sh.abs().max(1e-12)
            && (el_d2.d1[0] - exact_fd_sh).abs() < 1e-5 * exact_fd_sh.abs().max(1e-12),
        "d/dshape mismatch: ad={:.10e}, fd={:.10e}, exact={:.10e}",
        el_d2.d1[0],
        fd_sh,
        exact_fd_sh
    );
    assert!(
        (el_d2.d1[1] - fd_sc).abs() < 1e-4 * fd_sc.abs().max(1e-12)
            && (el_d2.d1[1] - exact_fd_sc).abs() < 1e-5 * exact_fd_sc.abs().max(1e-12),
        "d/dscale mismatch: ad={:.10e}, fd={:.10e}, exact={:.10e}",
        el_d2.d1[1],
        fd_sc,
        exact_fd_sc
    );
    assert!(
        (el_d2.d1[2] - fd_lam).abs() < 1e-5 * fd_lam.abs().max(1e-12)
            && (el_d2.d1[2] - exact_fd_lam).abs() < 1e-5 * exact_fd_lam.abs().max(1e-12),
        "d/dlam mismatch: ad={:.10e}, fd={:.10e}, exact={:.10e}",
        el_d2.d1[2],
        fd_lam,
        exact_fd_lam
    );
    assert!(
        (el_d2.d2[0][0] - fd2_sh).abs() < 1e-4 * fd2_sh.abs().max(1e-10)
            && (el_d2.d2[0][0] - exact_fd2_sh).abs() < 1e-4 * exact_fd2_sh.abs().max(1e-10),
        "d2/dshape2 mismatch: ad={:.10e}, fd={:.10e}, exact={:.10e}",
        el_d2.d2[0][0],
        fd2_sh,
        exact_fd2_sh
    );
    assert!(
        (el_d2.d2[1][1] - fd2_sc).abs() < 5e-3 * fd2_sc.abs().max(1e-10)
            && (el_d2.d2[1][1] - exact_fd2_sc).abs() < 1e-4 * exact_fd2_sc.abs().max(1e-10),
        "d2/dscale2 mismatch: ad={:.10e}, fd={:.10e}, exact={:.10e}",
        el_d2.d2[1][1],
        fd2_sc,
        exact_fd2_sc
    );
    assert!(
        (el_d2.d2[0][1] - fd2_sh_sc).abs() < 5e-3 * fd2_sh_sc.abs().max(1e-10)
            && (el_d2.d2[0][1] - exact_fd2_sh_sc).abs() < 1e-4 * exact_fd2_sh_sc.abs().max(1e-10),
        "d2/dshape_dscale mismatch: ad={:.10e}, fd={:.10e}, exact={:.10e}",
        el_d2.d2[0][1],
        fd2_sh_sc,
        exact_fd2_sh_sc
    );

    // Also verify Dual2 AD at shape = 0.001, scale = 0.30 against exact analytical derivatives.
    let sh_tiny = 0.001_f64;
    let h_tiny = 1e-6;
    let ex_tiny_dsh = (exact_cp_gamma_real_tranche(lambda_tot, sh_tiny + h_tiny, sc0, 0.23, 0.24)
        - exact_cp_gamma_real_tranche(lambda_tot, sh_tiny - h_tiny, sc0, 0.23, 0.24))
        / (2.0 * h_tiny);
    let ex_tiny_dsc = (exact_cp_gamma_real_tranche(lambda_tot, sh_tiny, sc0 + h_sc, 0.23, 0.24)
        - exact_cp_gamma_real_tranche(lambda_tot, sh_tiny, sc0 - h_sc, 0.23, 0.24))
        / (2.0 * h_sc);
    let ex_tiny_dlam =
        (exact_cp_gamma_real_tranche((lam0 + h_lam) * horizon, sh_tiny, sc0, 0.23, 0.24)
            - exact_cp_gamma_real_tranche((lam0 - h_lam) * horizon, sh_tiny, sc0, 0.23, 0.24))
            / (2.0 * h_lam);
    let p_tiny_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<3>::variable(lam0, 2),
        Dual2::one(),
        Dual2::variable(lam0, 2),
        Dual2::zero(),
        HawkesJumpDistribution::Gamma {
            shape: Dual2::variable(sh_tiny, 0),
            scale: Dual2::variable(sc0, 1),
        },
    );
    let el_tiny_d2 = hawkes_expected_tranche_losses_batch(
        &p_tiny_d2,
        horizon,
        &[(Dual2::from_value(0.23), Dual2::from_value(0.24))],
        cfg,
    )
    .unwrap()[0];
    assert!((el_tiny_d2.d1[0] - ex_tiny_dsh).abs() < 1e-4 * ex_tiny_dsh.abs().max(1e-12));
    assert!((el_tiny_d2.d1[1] - ex_tiny_dsc).abs() < 1e-4 * ex_tiny_dsc.abs().max(1e-12));
    assert!((el_tiny_d2.d1[2] - ex_tiny_dlam).abs() < 1e-4 * ex_tiny_dlam.abs().max(1e-12));

    let p_d1 = HawkesContagionParams::self_exciting_flat(
        Dual::<3>::variable(lam0, 2),
        Dual::one(),
        Dual::variable(lam0, 2),
        Dual::zero(),
        HawkesJumpDistribution::Gamma {
            shape: Dual::variable(sh0, 0),
            scale: Dual::variable(sc0, 1),
        },
    );
    let el_d1 = hawkes_expected_tranche_losses_batch(
        &p_d1,
        horizon,
        &[(Dual::from_value(0.23), Dual::from_value(0.24))],
        cfg,
    )
    .unwrap()[0];
    for j in 0..3 {
        assert!((el_d1.d[j] - el_d2.d1[j]).abs() < 1e-13 * el_d2.d1[j].abs().max(1e-15));
    }

    let _guard = TapeScope::guard_with_capacity(524_288);
    let (sh_tv, sc_tv, lam_tv) =
        TapeScope::with_active(|t| (t.input(sh0), t.input(sc0), t.input(lam0)));
    let p_tv = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        TapeVar::one(),
        lam_tv,
        TapeVar::zero(),
        HawkesJumpDistribution::Gamma {
            shape: sh_tv,
            scale: sc_tv,
        },
    );
    let el_tv = hawkes_expected_tranche_losses_batch(
        &p_tv,
        horizon,
        &[(TapeVar::from_f64(0.23), TapeVar::from_f64(0.24))],
        cfg,
    )
    .unwrap()[0];
    let g_tv = TapeScope::gradient_from(el_tv);
    assert!(
        (g_tv.gradient(sh_tv) - el_d2.d1[0]).abs() < 1e-10 * el_d2.d1[0].abs().max(1e-15),
        "TapeVar d/dshape mismatch: tv={:.15e}, d2={:.15e}",
        g_tv.gradient(sh_tv),
        el_d2.d1[0]
    );
    assert!(
        (g_tv.gradient(sc_tv) - el_d2.d1[1]).abs() < 1e-10 * el_d2.d1[1].abs().max(1e-15),
        "TapeVar d/dscale mismatch: tv={:.15e}, d2={:.15e}",
        g_tv.gradient(sc_tv),
        el_d2.d1[1]
    );
    assert!(
        (g_tv.gradient(lam_tv) - el_d2.d1[2]).abs() < 1e-10 * el_d2.d1[2].abs().max(1e-15),
        "TapeVar d/dlam mismatch: tv={:.15e}, d2={:.15e}",
        g_tv.gradient(lam_tv),
        el_d2.d1[2]
    );
}

/// Exact Poisson-mixture reference for zero-self-excitation Dassios-Zhao fixed-shock process
/// via conditioning on M_1 = 0, 1, 2, 3 shocks with composite Gauss-Legendre integration over shock times.
fn exact_dz_multi_shock_ref(
    lam_base: f64,
    rho_ext: f64,
    delta_ext: f64,
    ell: f64,
    ka: f64,
    kd: f64,
    k_order: usize,
) -> (f64, f64) {
    let gl32 = ql_math::quadrature::gauss_legendre(32);
    let gl16 = ql_math::quadrature::gauss_legendre(16);
    let burst = |u: f64| delta_ext * (1.0 - (-(1.0 - u)).exp());

    // Helper: Poisson(mu) tranche EL and default probability P(N >= k_order) via incomplete_gamma_p.
    let eval_cond = |mu: f64| -> (f64, f64) {
        let p_def_k = ql_math::incomplete_gamma_p(k_order as f64, mu);
        // Exact tranche expected loss E[min((ell*N - ka)_+, kd - ka)] = sum_n P(N=n) payoff(n).
        let n_lo = (ka / ell).floor() as usize;
        let n_hi = (kd / ell).ceil() as usize;
        let mut el = (kd - ka) * ql_math::incomplete_gamma_p((n_hi + 1) as f64, mu);
        // Add discrete terms n in [n_lo..=n_hi] using log-space Poisson PMF.
        if mu > 0.0 {
            for n in n_lo.max(1)..=n_hi {
                let payoff = (n as f64 * ell - ka).clamp(0.0, kd - ka);
                if payoff > 0.0 {
                    // P(N = n) = P(N >= n) - P(N >= n + 1) = P(n, mu) - P(n + 1, mu).
                    let pm = (ql_math::incomplete_gamma_p(n as f64, mu)
                        - ql_math::incomplete_gamma_p((n + 1) as f64, mu))
                    .max(0.0);
                    el += pm * payoff;
                }
            }
        }
        (el, p_def_k)
    };

    let (el0, pd0) = eval_cond(lam_base);
    let (mut el1, mut pd1) = (0.0, 0.0);
    for (&nx, &nw) in gl32.nodes().iter().zip(gl32.weights().iter()) {
        let u = 0.5 * (1.0 + nx);
        let (e, d) = eval_cond(lam_base + burst(u));
        el1 += 0.5 * nw * e;
        pd1 += 0.5 * nw * d;
    }
    let (mut el2, mut pd2) = (0.0, 0.0);
    for (&nx1, &nw1) in gl32.nodes().iter().zip(gl32.weights().iter()) {
        let b1 = burst(0.5 * (1.0 + nx1));
        for (&nx2, &nw2) in gl32.nodes().iter().zip(gl32.weights().iter()) {
            let b2 = burst(0.5 * (1.0 + nx2));
            let (e, d) = eval_cond(lam_base + b1 + b2);
            let w = 0.25 * nw1 * nw2;
            el2 += w * e;
            pd2 += w * d;
        }
    }
    let (mut el3, mut pd3) = (0.0, 0.0);
    for (&nx1, &nw1) in gl16.nodes().iter().zip(gl16.weights().iter()) {
        let b1 = burst(0.5 * (1.0 + nx1));
        for (&nx2, &nw2) in gl16.nodes().iter().zip(gl16.weights().iter()) {
            let b2 = burst(0.5 * (1.0 + nx2));
            let w12 = 0.25 * nw1 * nw2;
            for (&nx3, &nw3) in gl16.nodes().iter().zip(gl16.weights().iter()) {
                let b3 = burst(0.5 * (1.0 + nx3));
                let (e, d) = eval_cond(lam_base + b1 + b2 + b3);
                let w = 0.5 * w12 * nw3;
                el3 += w * e;
                pd3 += w * d;
            }
        }
    }
    let p0 = (-rho_ext).exp();
    let p1 = p0 * rho_ext;
    let p2 = p1 * rho_ext * 0.5;
    let p3 = p2 * rho_ext / 3.0;
    (
        p0 * el0 + p1 * el1 + p2 * el2 + p3 * el3,
        p0 * pd0 + p1 * pd1 + p2 * pd2 + p3 * pd3,
    )
}

#[test]
fn multi_shock_macro_burst_tranche_and_kth_accuracy() {
    let discount = HawkesDiscountCurve::FlatRate(0.03);

    // 1. Rare multi-shock regime: rho_ext = 0.01, delta_ext = 980.0, loss = 0.001, T = 1.0.
    let p1 = HawkesContagionParams {
        initial_intensity: 0.1,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(0.1),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.001 },
        ext_arrival_rate: 0.01,
        ext_excitation: 980.0,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };
    let (exact_el1, exact_pd850) =
        exact_dz_multi_shock_ref(0.1, 0.01, 980.0, 0.001, 0.85, 0.95, 850);

    let el_auto = hawkes_expected_tranche_losses_batch(
        &p1,
        1.0,
        &[(0.85, 0.95)],
        HawkesFourierConfig::default(),
    )
    .unwrap()[0];
    let rel_auto = (el_auto - exact_el1).abs() / exact_el1;
    assert!(
        rel_auto < 1e-4,
        "Auto multi-shock [0.85, 0.95] EL mismatch: got {el_auto:.10e}, exact {exact_el1:.10e}, rel={rel_auto:.3e}"
    );

    let el_cos = hawkes_expected_tranche_losses_batch(
        &p1,
        1.0,
        &[(0.85, 0.95)],
        HawkesFourierConfig {
            method: HawkesInversionMethod::DampedCos,
            ..HawkesFourierConfig::default()
        },
    )
    .unwrap()[0];
    let rel_cos = (el_cos - exact_el1).abs() / exact_el1;
    assert!(
        rel_cos < 1e-4,
        "DampedCos multi-shock [0.85, 0.95] EL mismatch: got {el_cos:.10e}, exact {exact_el1:.10e}, rel={rel_cos:.3e}"
    );

    let rep_k850 = price_hawkes_kth_to_default(
        &p1,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 850,
            notional: 1.0,
            recovery_rate: 0.40,
            running_spread: 0.01,
            payment_times: vec![1.0],
            accrual_fractions: Vec::new(),
            discount: discount.clone(),
        },
        HawkesFourierConfig::default(),
    )
    .unwrap();
    let got_pd850 = 1.0 - rep_k850.survival_curve[0];
    let rel_pd850 = (got_pd850 - exact_pd850).abs() / exact_pd850;
    assert!(
        rel_pd850 < 1e-4,
        "k=850 multi-shock default prob mismatch: got {got_pd850:.10e}, exact {exact_pd850:.10e}, rel={rel_pd850:.3e}"
    );

    // 2. Second multi-shock regime: rho_ext = 0.02, delta_ext = 950.0, k = 800.
    let p2 = HawkesContagionParams {
        ext_arrival_rate: 0.02,
        ext_excitation: 950.0,
        ..p1
    };
    let (_, exact_pd800) = exact_dz_multi_shock_ref(0.1, 0.02, 950.0, 0.001, 0.85, 0.95, 800);
    let rep_k800 = price_hawkes_kth_to_default(
        &p2,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 800,
            notional: 1.0,
            recovery_rate: 0.40,
            running_spread: 0.01,
            payment_times: vec![1.0],
            accrual_fractions: Vec::new(),
            discount,
        },
        HawkesFourierConfig::default(),
    )
    .unwrap();
    let got_pd800 = 1.0 - rep_k800.survival_curve[0];
    let rel_pd800 = (got_pd800 - exact_pd800).abs() / exact_pd800;
    assert!(
        rel_pd800 < 1e-4,
        "k=800 multi-shock default prob mismatch: got {got_pd800:.10e}, exact {exact_pd800:.10e}, rel={rel_pd800:.3e}"
    );
}

#[test]
fn fast_mean_reversion_equilibrium_tail_riccati_ad_and_zero_default_prob() {
    let ric_cfg = HawkesRiccatiConfig::default();
    let fcfg = HawkesFourierConfig::default();
    let discount = HawkesDiscountCurve::FlatRate(0.03);

    // 1. Exact zero-contagion Laplace transform parity for kappa*T in {350, 550, 10_000}.
    for &(kappa, horizon) in &[(35.0, 10.0), (55.0, 10.0), (2_000.0, 5.0)] {
        let lam0 = 2.0_f64;
        let theta = 1.5_f64;
        let ell = 0.01_f64;
        let u_val = -1.0_f64;
        let p = HawkesContagionParams::self_exciting_flat(
            lam0,
            kappa,
            theta,
            0.0,
            HawkesJumpDistribution::Fixed { loss: ell },
        );
        let res = hawkes_joint_laplace_transform(
            &p,
            horizon,
            HawkesComplex::from_real(u_val),
            HawkesComplex::from_real(0.0),
            HawkesComplex::from_real(0.0),
            ric_cfg,
        )
        .unwrap();
        let eu_m1 = (u_val * ell).exp_m1();
        let e_kt = (-kappa * horizon).exp();
        let b_exact = eu_m1 * (1.0 - e_kt) / kappa;
        let a_exact = theta * eu_m1 * (horizon - (1.0 - e_kt) / kappa);
        let log_exact = a_exact + b_exact * lam0;
        assert!(
            (res.log_transform.re - log_exact).abs() < 1e-11 * (1.0 + log_exact.abs()),
            "stiff kappa={kappa}, T={horizon} log_transform mismatch: got {:.14e}, exact {:.14e}",
            res.log_transform.re,
            log_exact
        );
    }

    // 2. Active self-excitation + exogenous shocks at kappa = 55, T = 10 and kappa = 2_000, T = 5:
    //    verify Riccati Dual2 cumulants match exact analytical moments AND Dual/Dual2/TapeVar AD vs FD!
    for &(kappa, horizon, delta_self) in &[(55.0, 10.0, 2_200.0), (2_000.0, 5.0, 80_000.0)] {
        let p_f = HawkesContagionParams {
            initial_intensity: 2.0,
            mean_reversion: kappa,
            baseline: PiecewiseBaselineIntensity::piecewise(
                vec![0.4 * horizon, horizon],
                vec![1.2, 1.8],
            ),
            self_excitation: delta_self, // eta = 0.40
            loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.01 },
            ext_arrival_rate: 0.30,
            ext_excitation: 0.25 * kappa,
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
        };
        let mom = hawkes_analytical_moments(&p_f, horizon).unwrap();

        let p_d2_cum = HawkesContagionParams {
            initial_intensity: Dual2::<3>::from_value(p_f.initial_intensity),
            mean_reversion: Dual2::from_value(kappa),
            baseline: PiecewiseBaselineIntensity::piecewise(
                p_f.baseline.knot_times.clone(),
                p_f.baseline
                    .levels
                    .iter()
                    .copied()
                    .map(Dual2::from_value)
                    .collect(),
            ),
            self_excitation: Dual2::from_value(delta_self),
            loss_distribution: HawkesJumpDistribution::Fixed {
                loss: Dual2::from_value(0.01),
            },
            ext_arrival_rate: Dual2::from_value(p_f.ext_arrival_rate),
            ext_excitation: Dual2::from_value(p_f.ext_excitation),
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: Dual2::one() },
        };
        let cum_res = hawkes_joint_laplace_transform(
            &p_d2_cum,
            horizon,
            HawkesComplex::from_real(Dual2::<3>::variable(0.0, 0)),
            HawkesComplex::from_real(Dual2::variable(0.0, 1)),
            HawkesComplex::from_real(Dual2::variable(0.0, 2)),
            ric_cfg,
        )
        .unwrap();
        let k_log = cum_res.log_transform.re;
        assert!(
            (mom.expected_cumulative_loss - k_log.d1[0]).abs()
                < 1e-9 * (1.0 + mom.expected_cumulative_loss)
        );
        assert!(
            (mom.expected_default_count - k_log.d1[1]).abs()
                < 1e-9 * (1.0 + mom.expected_default_count)
        );
        assert!(
            (mom.expected_intensity - k_log.d1[2]).abs() < 1e-9 * (1.0 + mom.expected_intensity)
        );
        assert!(
            (mom.variance_cumulative_loss - k_log.d2[0][0]).abs()
                < 1e-8 * (1.0 + mom.variance_cumulative_loss)
        );
        assert!(
            (mom.variance_default_count - k_log.d2[1][1]).abs()
                < 1e-8 * (1.0 + mom.variance_default_count)
        );

        // Parameter AD (Dual, Dual2, TapeVar) vs central FD on log_transform at u = -1.5 + 2.0i.
        let eval_lt = |kap: f64, del: f64| -> f64 {
            let mut p_c = p_f.clone();
            p_c.mean_reversion = kap;
            p_c.self_excitation = del;
            hawkes_joint_laplace_transform(
                &p_c,
                horizon,
                HawkesComplex::from_f64(-1.5, 2.0),
                HawkesComplex::from_f64(0.0, 0.0),
                HawkesComplex::from_f64(0.0, 0.0),
                ric_cfg,
            )
            .unwrap()
            .log_transform
            .re
        };
        let base_lt = eval_lt(kappa, delta_self);
        let h_k = 1e-4 * kappa;
        let h_d = 1e-4 * delta_self;
        let fd_k =
            (eval_lt(kappa + h_k, delta_self) - eval_lt(kappa - h_k, delta_self)) / (2.0 * h_k);
        let fd_d =
            (eval_lt(kappa, delta_self + h_d) - eval_lt(kappa, delta_self - h_d)) / (2.0 * h_d);
        let fd2_k = (eval_lt(kappa + h_k, delta_self) - 2.0 * base_lt
            + eval_lt(kappa - h_k, delta_self))
            / (h_k * h_k);
        let fd2_d = (eval_lt(kappa, delta_self + h_d) - 2.0 * base_lt
            + eval_lt(kappa, delta_self - h_d))
            / (h_d * h_d);

        let p_d2_p = HawkesContagionParams {
            initial_intensity: Dual2::<2>::from_value(p_f.initial_intensity),
            mean_reversion: Dual2::variable(kappa, 0),
            baseline: PiecewiseBaselineIntensity::piecewise(
                p_f.baseline.knot_times.clone(),
                p_f.baseline
                    .levels
                    .iter()
                    .copied()
                    .map(Dual2::from_value)
                    .collect(),
            ),
            self_excitation: Dual2::variable(delta_self, 1),
            loss_distribution: HawkesJumpDistribution::Fixed {
                loss: Dual2::from_value(0.01),
            },
            ext_arrival_rate: Dual2::from_value(p_f.ext_arrival_rate),
            ext_excitation: Dual2::from_value(p_f.ext_excitation),
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: Dual2::one() },
        };
        let lt_d2 = hawkes_joint_laplace_transform(
            &p_d2_p,
            horizon,
            HawkesComplex::from_f64(-1.5, 2.0),
            HawkesComplex::from_f64(0.0, 0.0),
            HawkesComplex::from_f64(0.0, 0.0),
            ric_cfg,
        )
        .unwrap()
        .log_transform
        .re;
        assert!((lt_d2.d1[0] - fd_k).abs() < 1e-7 * fd_k.abs().max(1e-8));
        assert!((lt_d2.d1[1] - fd_d).abs() < 1e-7 * fd_d.abs().max(1e-8));
        assert!((lt_d2.d2[0][0] - fd2_k).abs() < 1e-5 * fd2_k.abs().max(1e-6));
        assert!((lt_d2.d2[1][1] - fd2_d).abs() < 1e-5 * fd2_d.abs().max(1e-6));

        let _guard = TapeScope::guard_with_capacity(524_288);
        let (kap_tv, del_tv) = TapeScope::with_active(|t| (t.input(kappa), t.input(delta_self)));
        let p_tv = HawkesContagionParams {
            initial_intensity: TapeVar::from_f64(p_f.initial_intensity),
            mean_reversion: kap_tv,
            baseline: PiecewiseBaselineIntensity::piecewise(
                p_f.baseline.knot_times.clone(),
                p_f.baseline
                    .levels
                    .iter()
                    .copied()
                    .map(TapeVar::from_f64)
                    .collect(),
            ),
            self_excitation: del_tv,
            loss_distribution: HawkesJumpDistribution::Fixed {
                loss: TapeVar::from_f64(0.01),
            },
            ext_arrival_rate: TapeVar::from_f64(p_f.ext_arrival_rate),
            ext_excitation: TapeVar::from_f64(p_f.ext_excitation),
            ext_shock_distribution: HawkesJumpDistribution::Fixed {
                loss: TapeVar::one(),
            },
        };
        let lt_tv = hawkes_joint_laplace_transform(
            &p_tv,
            horizon,
            HawkesComplex::from_f64(-1.5, 2.0),
            HawkesComplex::from_f64(0.0, 0.0),
            HawkesComplex::from_f64(0.0, 0.0),
            ric_cfg,
        )
        .unwrap()
        .log_transform
        .re;
        let g = TapeScope::gradient_from(lt_tv);
        assert!((g.gradient(kap_tv) - lt_d2.d1[0]).abs() < 1e-11 * lt_d2.d1[0].abs().max(1e-12));
        assert!((g.gradient(del_tv) - lt_d2.d1[1]).abs() < 1e-11 * lt_d2.d1[1].abs().max(1e-12));
    }

    // 3. Stiff kappa = 2_000, T = 5.0 succeeds cleanly across CDO tranche, PMF, k-th, thinning, and WWR-CVA (+ Dual2 AD).
    let p_stiff = HawkesContagionParams::self_exciting_flat(
        1.2,
        2_000.0,
        1.2,
        40_000.0, // eta = 40_000 * 0.01 / 2_000 = 0.20
        HawkesJumpDistribution::Fixed { loss: 0.01 },
    );
    let sched_5y = quarterly_schedule(5);
    let tr_rep = price_hawkes_cdo_tranche(
        &p_stiff,
        &HawkesCdoTrancheSpec {
            side: ProtectionSide::Buyer,
            attachment: 0.03,
            detachment: 0.07,
            tranche_notional: 1.0,
            running_spread: 0.01,
            upfront_fraction: 0.0,
            payment_times: sched_5y.clone(),
            accrual_fractions: Vec::new(),
            discount: discount.clone(),
        },
        fcfg,
    )
    .unwrap();
    assert!(tr_rep.fair_tranche_spread > 0.0 && tr_rep.fair_tranche_spread.is_finite());

    let pmf = hawkes_default_count_pmf(&p_stiff, 5.0, 60, fcfg).unwrap();
    assert!((pmf.iter().sum::<f64>() - 1.0).abs() < 1e-10);

    let kth_rep = price_hawkes_kth_to_default(
        &p_stiff,
        &HawkesKthToDefaultSpec {
            side: ProtectionSide::Buyer,
            default_order_k: 3,
            notional: 1.0,
            recovery_rate: 0.40,
            running_spread: 0.01,
            payment_times: sched_5y,
            accrual_fractions: Vec::new(),
            discount: discount.clone(),
        },
        fcfg,
    )
    .unwrap();
    assert!(
        kth_rep.fair_spread > 0.0
            && kth_rep.survival_curve[0] > *kth_rep.survival_curve.last().unwrap()
    );

    let cva_spec = HawkesContagionWwrCvaSpec {
        idiosyncratic_hazard: 0.01,
        cpty_contagion_beta: 0.02,
        exposure_intensity_coupling: 0.0005,
        exposure_loss_coupling: 0.5,
        recovery_rate: 0.40,
        exposure_times: vec![1.0, 3.0, 5.0],
        exposure_profile: vec![1e6, 1.5e6, 0.8e6],
        epe_at_zero: 0.5e6,
        discount: discount.clone(),
        quadrature_order: 8,
    };
    let cva_rep = price_hawkes_contagion_wwr_cva(&p_stiff, &cva_spec, ric_cfg).unwrap();
    assert!(cva_rep.wwr_cva > cva_rep.independent_cva && cva_rep.wwr_uplift > 0.0);

    // Dual2 AD parity on stiff CVA w.r.t. exposure_loss_coupling.
    let h_cva1 = 1e-4;
    let h_cva2 = 5e-3;
    let cva_p1 = price_hawkes_contagion_wwr_cva(
        &p_stiff,
        &HawkesContagionWwrCvaSpec {
            exposure_loss_coupling: 0.5 + h_cva1,
            ..cva_spec.clone()
        },
        ric_cfg,
    )
    .unwrap()
    .wwr_cva;
    let cva_m1 = price_hawkes_contagion_wwr_cva(
        &p_stiff,
        &HawkesContagionWwrCvaSpec {
            exposure_loss_coupling: 0.5 - h_cva1,
            ..cva_spec.clone()
        },
        ric_cfg,
    )
    .unwrap()
    .wwr_cva;
    let cva_p2 = price_hawkes_contagion_wwr_cva(
        &p_stiff,
        &HawkesContagionWwrCvaSpec {
            exposure_loss_coupling: 0.5 + h_cva2,
            ..cva_spec.clone()
        },
        ric_cfg,
    )
    .unwrap()
    .wwr_cva;
    let cva_m2 = price_hawkes_contagion_wwr_cva(
        &p_stiff,
        &HawkesContagionWwrCvaSpec {
            exposure_loss_coupling: 0.5 - h_cva2,
            ..cva_spec.clone()
        },
        ric_cfg,
    )
    .unwrap()
    .wwr_cva;
    let fd_cva1 = (cva_p1 - cva_m1) / (2.0 * h_cva1);
    let fd_cva2 = (cva_p2 - 2.0 * cva_rep.wwr_cva + cva_m2) / (h_cva2 * h_cva2);
    let p_stiff_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<1>::from_value(1.2),
        Dual2::from_value(2_000.0),
        Dual2::from_value(1.2),
        Dual2::from_value(40_000.0),
        HawkesJumpDistribution::Fixed {
            loss: Dual2::from_value(0.01),
        },
    );
    let cva_d2 = price_hawkes_contagion_wwr_cva(
        &p_stiff_d2,
        &HawkesContagionWwrCvaSpec {
            idiosyncratic_hazard: Dual2::from_value(0.01),
            cpty_contagion_beta: Dual2::from_value(0.02),
            exposure_intensity_coupling: Dual2::from_value(0.0005),
            exposure_loss_coupling: Dual2::variable(0.5, 0),
            recovery_rate: Dual2::from_value(0.40),
            exposure_times: vec![1.0, 3.0, 5.0],
            exposure_profile: vec![
                Dual2::from_value(1e6),
                Dual2::from_value(1.5e6),
                Dual2::from_value(0.8e6),
            ],
            epe_at_zero: Dual2::from_value(0.5e6),
            discount: HawkesDiscountCurve::FlatRate(Dual2::from_value(0.03)),
            quadrature_order: 8,
        },
        ric_cfg,
    )
    .unwrap();
    assert!(
        (cva_d2.wwr_cva.d1[0] - fd_cva1).abs() < 1e-6 * fd_cva1.abs().max(1.0),
        "stiff CVA d1 mismatch: ad={:.8e}, fd={:.8e}",
        cva_d2.wwr_cva.d1[0],
        fd_cva1
    );
    assert!(
        (cva_d2.wwr_cva.d2[0][0] - fd_cva2).abs() < 1e-4 * fd_cva2.abs().max(1.0),
        "stiff CVA d2 mismatch: ad={:.8e}, fd={:.8e}",
        cva_d2.wwr_cva.d2[0][0],
        fd_cva2
    );

    // Also verify stiff calibration at kappa = 55.0, T = 10.0 converges cleanly!
    let true_stiff_cal = HawkesContagionParams::self_exciting_flat(
        2.5,
        55.0,
        1.5,
        1_800.0,
        HawkesJumpDistribution::Fixed { loss: 0.01 },
    );
    let sched_10y: Vec<f64> = (1..=10).map(|i| i as f64).collect();
    let sched_1y = vec![0.25, 0.5, 0.75, 1.0];
    let price_par = |ka: f64, kd: f64, sched: &[f64]| -> f64 {
        price_hawkes_cdo_tranche(
            &true_stiff_cal,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: ka,
                detachment: kd,
                tranche_notional: 1.0,
                running_spread: 0.0,
                upfront_fraction: 0.0,
                payment_times: sched.to_vec(),
                accrual_fractions: Vec::new(),
                discount: discount.clone(),
            },
            fcfg,
        )
        .unwrap()
        .fair_tranche_spread
    };
    let stiff_quotes = vec![
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_1y.clone(),
            target_spread: price_par(0.0, 1.0, &sched_1y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::IndexParSpread {
            payment_times: sched_10y.clone(),
            target_spread: price_par(0.0, 1.0, &sched_10y),
            weight: 20.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.05,
            detachment: 0.15,
            payment_times: sched_10y.clone(),
            target_spread: price_par(0.05, 0.15, &sched_10y),
            weight: 2.0,
        },
        HawkesCalibrationQuote::TrancheParSpread {
            attachment: 0.15,
            detachment: 0.30,
            payment_times: sched_10y.clone(),
            target_spread: price_par(0.15, 0.30, &sched_10y),
            weight: 5.0,
        },
    ];
    let stiff_guess = HawkesContagionParams::self_exciting_flat(
        2.2,
        50.0,
        1.4,
        1_600.0,
        HawkesJumpDistribution::Fixed { loss: 0.01 },
    );
    let cal_stiff = calibrate_hawkes_contagion_tranches(
        &stiff_guess,
        &stiff_quotes,
        &discount,
        HawkesCalibrationConfig::default(),
    )
    .unwrap();
    assert!(
        cal_stiff.max_abs_error < 1e-8,
        "stiff calibration max_abs_error={:.3e}",
        cal_stiff.max_abs_error
    );

    // 4. Stiff zero-default probability p0(T) at kappa = 20_000, T = 10, rho_ext = 0.5, delta_ext = 50_000 (< 1e-12 rel err).
    let (kap_hi, t_hi, rho_hi, del_hi) = (20_000.0_f64, 10.0_f64, 0.5_f64, 50_000.0_f64);
    let p_hi = HawkesContagionParams {
        initial_intensity: 0.05,
        mean_reversion: kap_hi,
        baseline: PiecewiseBaselineIntensity::constant(0.05),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.01 },
        ext_arrival_rate: rho_hi,
        ext_excitation: del_hi,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };
    let thin_hi = thin_hawkes_to_constituents(
        &p_hi,
        &HawkesConstituentThinningSpec {
            constituent_weights: vec![1.0, 1.0],
            horizon: t_hi,
            payment_times: Vec::new(),
            recovery_rate: 0.40,
            discount,
        },
        ric_cfg,
    )
    .unwrap();
    let got_p0 = thin_hi.pairwise_joint_survival[0][1];

    // High-resolution split reference integral over [0, 0.002] (200 panels) + [0.002, 10.0] (exact constant).
    let gl = ql_math::quadrature::gauss_legendre(16);
    let t_split = 0.002_f64;
    let n_bl = 200usize;
    let dt_bl = t_split / n_bl as f64;
    let mut a_ext_ref = 0.0;
    for s in 0..n_bl {
        let mid = (s as f64 + 0.5) * dt_bl;
        let half = 0.5 * dt_bl;
        for (&nx, &nw) in gl.nodes().iter().zip(gl.weights().iter()) {
            let tau = mid + half * nx;
            let b0 = (-kap_hi * tau).exp_m1() / kap_hi;
            a_ext_ref += rho_hi * ((del_hi * b0).exp() - 1.0) * nw * half;
        }
    }
    a_ext_ref += rho_hi * ((-del_hi / kap_hi).exp() - 1.0) * (t_hi - t_split);
    let b0_t = (-kap_hi * t_hi).exp_m1() / kap_hi;
    let ib0_t = -(t_hi + b0_t) / kap_hi;
    let exact_p0 = (kap_hi * 0.05 * ib0_t + a_ext_ref + b0_t * 0.05).exp();
    let rel_p0 = (got_p0 - exact_p0).abs() / exact_p0;
    assert!(
        rel_p0 < 1e-12,
        "stiff kappa=20_000 p0(10) mismatch: got {got_p0:.15e}, exact {exact_p0:.15e}, rel={rel_p0:.3e}"
    );
}

#[test]
fn tape_safe_validate_and_constituent_thinning_nonfinite_guards() {
    // 1. Direct HawkesContagionParams::<TapeVar>::validate() leaks zero ops across all 4 jump distributions.
    {
        let _guard = TapeScope::guard_with_capacity(65_536);
        let (lam_tv, kap_tv, del_tv, loss_tv, sh_tv, sc_tv) = TapeScope::with_active(|t| {
            (
                t.input(1.0),
                t.input(1.0),
                t.input(120.0),
                t.input(0.02),
                t.input(2.0),
                t.input(0.01),
            )
        });
        let len0 = TapeScope::with_active(|t| t.len());

        let super_dists = [
            HawkesJumpDistribution::Fixed { loss: loss_tv },
            HawkesJumpDistribution::DiscreteTable {
                losses: vec![loss_tv, sc_tv],
                probabilities: vec![TapeVar::from_f64(0.6), TapeVar::from_f64(0.4)],
            },
            HawkesJumpDistribution::Exponential { mean: loss_tv },
            HawkesJumpDistribution::Gamma {
                shape: sh_tv,
                scale: sc_tv,
            },
        ];
        for dist in super_dists {
            let p_super = HawkesContagionParams::self_exciting_flat(
                lam_tv,
                kap_tv,
                TapeVar::one(),
                del_tv,
                dist,
            );
            assert!(matches!(
                p_super.validate(),
                Err(HawkesContagionError::SupercriticalProcess(_))
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), len0);
        }

        let p_valid = HawkesContagionParams::self_exciting_flat(
            lam_tv,
            kap_tv,
            TapeVar::one(),
            TapeVar::from_f64(10.0),
            HawkesJumpDistribution::Gamma {
                shape: sh_tv,
                scale: sc_tv,
            },
        );
        assert!(p_valid.validate().is_ok());
        assert_eq!(TapeScope::with_active(|t| t.len()), len0);
    }

    // 2. thin_hawkes_to_constituents rejects zero/underflowed risky annuity with NonFiniteResult & 0 leaked tape ops.
    let p_f64 = HawkesContagionParams::self_exciting_flat(
        1.0,
        1.0,
        1.0,
        10.0,
        HawkesJumpDistribution::Fixed { loss: 0.01 },
    );
    let err_f64 = thin_hawkes_to_constituents(
        &p_f64,
        &HawkesConstituentThinningSpec {
            constituent_weights: vec![1.0, 2.0],
            horizon: 5.0,
            payment_times: vec![1.0, 2.0, 5.0],
            recovery_rate: 0.40,
            discount: HawkesDiscountCurve::FlatRate(1_000.0),
        },
        HawkesRiccatiConfig::default(),
    );
    assert!(
        matches!(err_f64, Err(HawkesContagionError::NonFiniteResult(_))),
        "expected NonFiniteResult for extreme discount in thin_hawkes_to_constituents, got {err_f64:?}"
    );

    let _guard = TapeScope::guard_with_capacity(131_072);
    let (lam_tv, r_tv) = TapeScope::with_active(|t| (t.input(1.0), t.input(1_000.0)));
    let len0 = TapeScope::with_active(|t| t.len());
    let p_tv = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        TapeVar::one(),
        TapeVar::one(),
        TapeVar::from_f64(10.0),
        HawkesJumpDistribution::Fixed {
            loss: TapeVar::from_f64(0.01),
        },
    );
    let err_tv = thin_hawkes_to_constituents(
        &p_tv,
        &HawkesConstituentThinningSpec {
            constituent_weights: vec![TapeVar::one(), TapeVar::from_f64(2.0)],
            horizon: 5.0,
            payment_times: vec![1.0, 2.0, 5.0],
            recovery_rate: TapeVar::from_f64(0.40),
            discount: HawkesDiscountCurve::FlatRate(r_tv),
        },
        HawkesRiccatiConfig::default(),
    );
    assert!(matches!(
        err_tv,
        Err(HawkesContagionError::NonFiniteResult(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len0);
}

/// Tail-safe exact Compound Poisson(Lambda) + Gamma(shape, beta) tranche expected loss.
fn exact_cp_gamma_tail_safe_tranche(
    lambda_tot: f64,
    shape: f64,
    beta: f64,
    ka: f64,
    kd: f64,
) -> f64 {
    let mut p_n = (-lambda_tot).exp();
    let mut total = 0.0;
    let (xa, xd) = (ka / beta, kd / beta);
    for n in 1..=250 {
        p_n *= lambda_tot / n as f64;
        if p_n < 1e-22 && n as f64 > lambda_tot + 35.0 {
            break;
        }
        let a = n as f64 * shape;
        let mean = a * beta;
        let qa = ql_math::incomplete_gamma_q(a, xa);
        let qd = ql_math::incomplete_gamma_q(a, xd);
        let qa1 = ql_math::incomplete_gamma_q(a + 1.0, xa);
        let qd1 = ql_math::incomplete_gamma_q(a + 1.0, xd);
        let term = if xa >= a + 1.0 {
            (mean * qa1 - ka * qa) - (mean * qd1 - kd * qd)
        } else {
            let pa1 = ql_math::incomplete_gamma_p(a + 1.0, xa);
            let pd1 = ql_math::incomplete_gamma_p(a + 1.0, xd);
            kd * qd - ka * qa + mean * (pd1 - pa1)
        };
        total += p_n * term;
    }
    total
}

/// Exact Compound Poisson(Lambda) tranche expected loss for a two-point discrete severity table (`l0 <= l1`).
fn exact_cp_two_point_discrete_tranche(
    lambda_tot: f64,
    l0: f64,
    p0_jump: f64,
    l1: f64,
    p1_jump: f64,
    ka: f64,
    kd: f64,
) -> f64 {
    let width = kd - ka;
    let n_sat = (kd / l0.min(l1)).ceil() as usize;
    let mut total = width * ql_math::incomplete_gamma_p((n_sat + 1) as f64, lambda_tot);
    if lambda_tot <= 0.0 {
        return total;
    }
    let ratio = p1_jump / p0_jump;
    for n in 1..=n_sat {
        let w_n = (ql_math::incomplete_gamma_p(n as f64, lambda_tot)
            - ql_math::incomplete_gamma_p((n + 1) as f64, lambda_tot))
        .max(0.0);
        if w_n == 0.0 {
            continue;
        }
        let mut layer_el = 0.0;
        let mut binom = p0_jump.powi(n as i32);
        for j in 0..=n {
            if j > 0 {
                binom *= ((n - j + 1) as f64 / j as f64) * ratio;
            }
            let loss = (n - j) as f64 * l0 + j as f64 * l1;
            layer_el += binom * (loss - ka).clamp(0.0, width);
        }
        total += w_n * layer_el;
    }
    total
}

/// Exact Poisson-mixture reference for zero-self-excitation Dassios-Zhao fixed-shock process
/// with arbitrary conditional tranche evaluator `cond_el(mu)`.
fn exact_dz_shock_mixture_ref(
    lam_base: f64,
    rho_ext: f64,
    delta_ext: f64,
    cond_el: impl Fn(f64) -> f64,
) -> f64 {
    let gl32 = ql_math::quadrature::gauss_legendre(32);
    let gl16 = ql_math::quadrature::gauss_legendre(16);
    let burst = |u: f64| delta_ext * (1.0 - (-(1.0 - u)).exp());
    let u_split = (1.0 - (120.0 / delta_ext.max(1.0)).min(0.5)).clamp(0.5, 0.999);

    let el0 = cond_el(lam_base);
    let mut el1 = 0.0;
    for &(a, b) in &[(0.0, u_split), (u_split, 1.0)] {
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        for (&nx, &nw) in gl32.nodes().iter().zip(gl32.weights().iter()) {
            el1 += half * nw * cond_el(lam_base + burst(mid + half * nx));
        }
    }
    let mut el2 = 0.0;
    for (&nx1, &nw1) in gl16.nodes().iter().zip(gl16.weights().iter()) {
        let b1 = burst(0.5 * (1.0 + nx1));
        for (&nx2, &nw2) in gl16.nodes().iter().zip(gl16.weights().iter()) {
            let b2 = burst(0.5 * (1.0 + nx2));
            el2 += 0.25 * nw1 * nw2 * cond_el(lam_base + b1 + b2);
        }
    }
    let p0 = (-rho_ext).exp();
    let p1 = p0 * rho_ext;
    let p2 = p1 * rho_ext * 0.5;
    p0 * el0 + p1 * el1 + p2 * el2
}

#[test]
fn unified_gamma_cp_damped_cos_across_shapes_and_ad() {
    let cfg = HawkesFourierConfig::default();
    let discount = HawkesDiscountCurve::FlatRate(0.03);
    let sched_1y = vec![0.25, 0.5, 0.75, 1.0];

    // 1. Gamma(shape=1.001, scale=0.01) CDO tranche pricing at lam=0.2 and lam=1.0 on [0.15, 0.30] and [0.30, 1.0].
    for &lam in &[0.2, 1.0] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::Gamma {
                shape: 1.001,
                scale: 0.01,
            },
        );
        for &(ka, kd) in &[(0.15, 0.30), (0.30, 1.0)] {
            let rep = price_hawkes_cdo_tranche(
                &p,
                &HawkesCdoTrancheSpec {
                    side: ProtectionSide::Buyer,
                    attachment: ka,
                    detachment: kd,
                    tranche_notional: 1e7,
                    running_spread: 0.0,
                    upfront_fraction: 0.0,
                    payment_times: sched_1y.clone(),
                    accrual_fractions: Vec::new(),
                    discount: discount.clone(),
                },
                cfg,
            )
            .unwrap();
            assert!(
                rep.fair_tranche_spread > 0.0 && rep.protection_leg_pv > 0.0,
                "Gamma(1.001) lam={lam} [{ka},{kd}] non-positive spread/PV: spread={:.6e}, pv={:.6e}",
                rep.fair_tranche_spread,
                rep.protection_leg_pv
            );
            let curve = &rep.expected_portfolio_tranche_loss_curve;
            assert!(
                curve.iter().all(|&x| x > 0.0) && curve.windows(2).all(|w| w[1] > w[0]),
                "Gamma(1.001) lam={lam} [{ka},{kd}] EL curve must be strictly positive & increasing: {curve:?}"
            );
            for (&t, &el) in sched_1y.iter().zip(curve.iter()) {
                let exact = exact_cp_gamma_tail_safe_tranche(lam * t, 1.001, 0.01, ka, kd);
                let rel = (el - exact).abs() / exact;
                assert!(
                    rel < 1e-6,
                    "Gamma(1.001) lam={lam} t={t} [{ka},{kd}]: got {el:.12e}, exact {exact:.12e}, rel={rel:.3e}"
                );
            }
        }
    }

    // 2. Multi-jump small-shape Gamma(0.001) at Lambda = 5.0 (and Lambda = 1.0): primal & Dual2 d/dshape (< 1e-6).
    for &(lam, scale, ka, kd) in &[
        (5.0, 0.10, 0.30, 1.0),
        (5.0, 0.10, 0.0, 0.03),
        (5.0, 0.10, 0.03, 0.07),
        (5.0, 1.0, 0.0, 0.03),
        (1.0, 5.0, 0.0, 0.03),
        (5.0, 0.01, 0.03, 0.07),
    ] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::Gamma {
                shape: 0.001,
                scale,
            },
        );
        let el = hawkes_expected_tranche_losses_batch(&p, 1.0, &[(ka, kd)], cfg).unwrap()[0];
        let exact = exact_cp_gamma_tail_safe_tranche(lam, 0.001, scale, ka, kd);
        let rel = (el - exact).abs() / exact;
        assert!(
            rel < 1e-6,
            "Gamma(0.001, {scale}) lam={lam} [{ka},{kd}]: got {el:.12e}, exact {exact:.12e}, rel={rel:.3e}"
        );

        let h = 1e-6;
        let exact_dsh = (exact_cp_gamma_tail_safe_tranche(lam, 0.001 + h, scale, ka, kd)
            - exact_cp_gamma_tail_safe_tranche(lam, 0.001 - h, scale, ka, kd))
            / (2.0 * h);
        let p_d2 = HawkesContagionParams::self_exciting_flat(
            Dual2::<1>::from_value(lam),
            Dual2::one(),
            Dual2::from_value(lam),
            Dual2::zero(),
            HawkesJumpDistribution::Gamma {
                shape: Dual2::variable(0.001, 0),
                scale: Dual2::from_value(scale),
            },
        );
        let el_d2 = hawkes_expected_tranche_losses_batch(
            &p_d2,
            1.0,
            &[(Dual2::from_value(ka), Dual2::from_value(kd))],
            cfg,
        )
        .unwrap()[0];
        let rel_dsh = (el_d2.d1[0] - exact_dsh).abs() / exact_dsh.abs().max(1e-15);
        assert!(
            rel_dsh < 1e-6,
            "Gamma(0.001, {scale}) lam={lam} [{ka},{kd}] Dual2 d/dshape: ad={:.10e}, exact={:.10e}, rel={rel_dsh:.3e}",
            el_d2.d1[0],
            exact_dsh
        );
    }

    // 3. Smooth C^inf Dual & Dual2 d/dshape across shape = 1.0 and shape = 2.0 (< 1e-6).
    for &sh0 in &[1.0_f64, 2.0_f64] {
        let (lam, horizon, scale, ka, kd) = (0.10, 0.10, 0.01, 0.15, 0.30);
        let h1 = 1e-5;
        let h2 = 1e-4;
        let ex0 = exact_cp_gamma_tail_safe_tranche(lam * horizon, sh0, scale, ka, kd);
        let ex_d1 = (exact_cp_gamma_tail_safe_tranche(lam * horizon, sh0 + h1, scale, ka, kd)
            - exact_cp_gamma_tail_safe_tranche(lam * horizon, sh0 - h1, scale, ka, kd))
            / (2.0 * h1);
        let ex_d2 = (exact_cp_gamma_tail_safe_tranche(lam * horizon, sh0 + h2, scale, ka, kd)
            - 2.0 * ex0
            + exact_cp_gamma_tail_safe_tranche(lam * horizon, sh0 - h2, scale, ka, kd))
            / (h2 * h2);

        let p_d1 = HawkesContagionParams::self_exciting_flat(
            Dual::<1>::from_value(lam),
            Dual::one(),
            Dual::from_value(lam),
            Dual::zero(),
            HawkesJumpDistribution::Gamma {
                shape: Dual::variable(sh0, 0),
                scale: Dual::from_value(scale),
            },
        );
        let el_d1 = hawkes_expected_tranche_losses_batch(
            &p_d1,
            horizon,
            &[(Dual::from_value(ka), Dual::from_value(kd))],
            cfg,
        )
        .unwrap()[0];
        let rel1 = (el_d1.d[0] - ex_d1).abs() / ex_d1.abs();
        assert!(
            rel1 < 1e-6,
            "Gamma(shape={sh0}) Dual d/dshape: ad={:.10e}, exact={:.10e}, rel={rel1:.3e}",
            el_d1.d[0],
            ex_d1
        );

        let p_d2 = HawkesContagionParams::self_exciting_flat(
            Dual2::<1>::from_value(lam),
            Dual2::one(),
            Dual2::from_value(lam),
            Dual2::zero(),
            HawkesJumpDistribution::Gamma {
                shape: Dual2::variable(sh0, 0),
                scale: Dual2::from_value(scale),
            },
        );
        let el_d2 = hawkes_expected_tranche_losses_batch(
            &p_d2,
            horizon,
            &[(Dual2::from_value(ka), Dual2::from_value(kd))],
            cfg,
        )
        .unwrap()[0];
        let rel2 = (el_d2.d2[0][0] - ex_d2).abs() / ex_d2.abs();
        assert!(
            rel2 < 1e-5,
            "Gamma(shape={sh0}) Dual2 d2/dshape2: ad={:.10e}, exact={:.10e}, rel={rel2:.3e}",
            el_d2.d2[0][0],
            ex_d2
        );

        let _guard = TapeScope::guard_with_capacity(524_288);
        let sh_tv = TapeScope::with_active(|t| t.input(sh0));
        let p_tv = HawkesContagionParams::self_exciting_flat(
            TapeVar::from_f64(lam),
            TapeVar::one(),
            TapeVar::from_f64(lam),
            TapeVar::zero(),
            HawkesJumpDistribution::Gamma {
                shape: sh_tv,
                scale: TapeVar::from_f64(scale),
            },
        );
        let el_tv = hawkes_expected_tranche_losses_batch(
            &p_tv,
            horizon,
            &[(TapeVar::from_f64(ka), TapeVar::from_f64(kd))],
            cfg,
        )
        .unwrap()[0];
        let g_tv = TapeScope::gradient_from(el_tv).gradient(sh_tv);
        assert!(
            (g_tv - el_d1.d[0]).abs() < 1e-10 * el_d1.d[0].abs(),
            "Gamma(shape={sh0}) TapeVar d/dshape mismatch: tv={g_tv:.10e}, dual={:.10e}",
            el_d1.d[0]
        );
    }

    // 3b. Active self-excitation at shape = 1.0 and 1.001: Dual d/dshape matches central FD cleanly.
    for &sh0 in &[1.0_f64, 1.001_f64] {
        let eval_se = |sh: f64| -> f64 {
            let p = HawkesContagionParams::self_exciting_flat(
                1.0,
                1.0,
                1.0,
                35.0,
                HawkesJumpDistribution::Gamma {
                    shape: sh,
                    scale: 0.01,
                },
            );
            hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.03, 0.15)], cfg).unwrap()[0]
        };
        let h = 1e-4;
        let fd_se = (eval_se(sh0 + h) - eval_se(sh0 - h)) / (2.0 * h);
        let p_se_d = HawkesContagionParams::self_exciting_flat(
            Dual::<1>::one(),
            Dual::one(),
            Dual::one(),
            Dual::from_value(35.0),
            HawkesJumpDistribution::Gamma {
                shape: Dual::variable(sh0, 0),
                scale: Dual::from_value(0.01),
            },
        );
        let el_se_d = hawkes_expected_tranche_losses_batch(
            &p_se_d,
            1.0,
            &[(Dual::from_value(0.03), Dual::from_value(0.15))],
            cfg,
        )
        .unwrap()[0];
        let rel_se = (el_se_d.d[0] - fd_se).abs() / fd_se.abs();
        assert!(
            rel_se < 1e-5,
            "Active self-excitation Gamma(shape={sh0}) d/dshape: ad={:.10e}, fd={:.10e}, rel={rel_se:.3e}",
            el_se_d.d[0],
            fd_se
        );
    }

    // 4. Dual AD w.r.t. self_excitation right at delta_self = 0.0 matches forward FD,
    // and frequent moderate macro shocks with small-shape Gamma(0.001, 0.10) match exact mixture.
    let eval_self = |delta_self: f64| -> f64 {
        let p = HawkesContagionParams::self_exciting_flat(
            1.0,
            1.0,
            1.0,
            delta_self,
            HawkesJumpDistribution::Gamma {
                shape: 1.5,
                scale: 0.01,
            },
        );
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.02, 0.08)], cfg).unwrap()[0]
    };
    let h_self = 1e-4;
    let fd_self =
        (eval_self(2.0 * h_self) * -0.5 + eval_self(h_self) * 2.0 - eval_self(0.0) * 1.5) / h_self;
    let p_self_d = HawkesContagionParams::self_exciting_flat(
        Dual::<1>::one(),
        Dual::one(),
        Dual::one(),
        Dual::variable(0.0, 0),
        HawkesJumpDistribution::Gamma {
            shape: Dual::from_value(1.5),
            scale: Dual::from_value(0.01),
        },
    );
    let el_self_d = hawkes_expected_tranche_losses_batch(
        &p_self_d,
        1.0,
        &[(Dual::from_value(0.02), Dual::from_value(0.08))],
        cfg,
    )
    .unwrap()[0];
    let rel_self = (el_self_d.d[0] - fd_self).abs() / fd_self.abs().max(1e-12);
    assert!(
        rel_self < 1e-5,
        "d/d(self_excitation) at 0 mismatch: ad={:.10e}, fd={:.10e}, rel={rel_self:.3e}",
        el_self_d.d[0],
        fd_self
    );

    let p_freq_shock = HawkesContagionParams {
        initial_intensity: 0.1,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(0.1),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: 0.001,
            scale: 0.10,
        },
        ext_arrival_rate: 2.0,
        ext_excitation: 0.5,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };
    let el_freq =
        hawkes_expected_tranche_losses_batch(&p_freq_shock, 1.0, &[(0.30, 1.0)], cfg).unwrap()[0];
    let mc_freq = simulate_hawkes_contagion_mc(
        &p_freq_shock,
        &HawkesMcConfig {
            num_paths: 100_000,
            seed: 777_001,
            horizon: 1.0,
            tranches: vec![(0.30, 1.0)],
            kth_orders: vec![],
            max_events_per_path: 10_000,
        },
    )
    .unwrap();
    let (mc_el, mc_se) = mc_freq.tranche_expected_losses[0];
    assert!(
        el_freq > 0.0 && (el_freq - mc_el).abs() < 3.5 * mc_se.max(1e-9),
        "Gamma(0.001) frequent-shock mismatch: fourier={el_freq:.10e}, mc={mc_el:.10e}, se={mc_se:.3e}"
    );
}

#[test]
fn compact_damped_cos_discrete_cp_kinks_and_severe_macro_shocks() {
    let cfg_auto = HawkesFourierConfig::default();
    let cfg_cos = HawkesFourierConfig {
        method: HawkesInversionMethod::DampedCos,
        ..HawkesFourierConfig::default()
    };

    // 1. Zero-macro-shock DiscreteTable([0.001, 0.002], [0.6, 0.4]) at T=0.10 on [0.001, 0.005] (< 1e-10).
    let p_kink = HawkesContagionParams::self_exciting_flat(
        0.05,
        1.0,
        0.05,
        0.0,
        HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.001, 0.002],
            probabilities: vec![0.6, 0.4],
        },
    );
    let el_kink = hawkes_expected_tranche_losses_batch(&p_kink, 0.10, &[(0.001, 0.005)], cfg_auto)
        .unwrap()[0];
    let exact_kink =
        exact_cp_two_point_discrete_tranche(0.005, 0.001, 0.6, 0.002, 0.4, 0.001, 0.005);
    let rel_kink = (el_kink - exact_kink).abs() / exact_kink;
    assert!(
        rel_kink < 1e-10,
        "Zero-shock DiscreteTable kink mismatch: got {el_kink:.14e}, exact {exact_kink:.14e}, rel={rel_kink:.3e}"
    );

    // 2. Multi-shock rho_ext=0.01, delta_ext=980, T=1.0 with DiscreteTable([0.001]) (Auto)
    //    and Fixed(0.001) (DampedCos) on [0.001, 0.005] and [0.85, 0.95] at lam=0.1 and lam=1.0 (< 1e-4).
    for &lam in &[0.1, 1.0] {
        let p_dt = HawkesContagionParams {
            initial_intensity: lam,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(lam),
            self_excitation: 0.0,
            loss_distribution: HawkesJumpDistribution::DiscreteTable {
                losses: vec![0.001],
                probabilities: vec![1.0],
            },
            ext_arrival_rate: 0.01,
            ext_excitation: 980.0,
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
        };
        let p_fx = HawkesContagionParams {
            loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.001 },
            ..p_dt.clone()
        };
        for &(ka, kd) in &[(0.001, 0.005), (0.85, 0.95)] {
            let (exact, _) = exact_dz_multi_shock_ref(lam, 0.01, 980.0, 0.001, ka, kd, 850);
            let el_dt =
                hawkes_expected_tranche_losses_batch(&p_dt, 1.0, &[(ka, kd)], cfg_auto).unwrap()[0];
            let el_fx =
                hawkes_expected_tranche_losses_batch(&p_fx, 1.0, &[(ka, kd)], cfg_cos).unwrap()[0];
            let rel_dt = (el_dt - exact).abs() / exact;
            let rel_fx = (el_fx - exact).abs() / exact;
            assert!(
                rel_dt < 1e-4,
                "Multi-shock DiscreteTable lam={lam} [{ka},{kd}]: got {el_dt:.10e}, exact {exact:.10e}, rel={rel_dt:.3e}"
            );
            assert!(
                rel_fx < 1e-4,
                "Multi-shock Fixed(DampedCos) lam={lam} [{ka},{kd}]: got {el_fx:.10e}, exact {exact:.10e}, rel={rel_fx:.3e}"
            );
        }
    }

    // 3. Rare severe macro shock (lam=1.0, rho_ext=0.001, delta_ext=5_000, T=1.0) across
    //    DiscreteTable([0.01]), DiscreteTable([0.008, 0.012]), and Gamma(2.0, 0.005) on
    //    [0.0, 0.03], [0.03, 0.07], [0.07, 0.15] and capped portfolio loss [0.0, 1.0].
    let severe_tranches = [(0.0, 0.03), (0.03, 0.07), (0.07, 0.15)];
    let jensen_bound = (-0.001_f64).exp() * 0.01 + (1.0 - (-0.001_f64).exp()) * 1.0;

    // 3a. DiscreteTable([0.01])
    let p_sev_dt1 = HawkesContagionParams {
        initial_intensity: 1.0,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(1.0),
        self_excitation: 0.0,
        loss_distribution: HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.01],
            probabilities: vec![1.0],
        },
        ext_arrival_rate: 0.001,
        ext_excitation: 5_000.0,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
    };
    let els_sev_dt1 =
        hawkes_expected_tranche_losses_batch(&p_sev_dt1, 1.0, &severe_tranches, cfg_auto).unwrap();
    let cap_sev_dt1 = hawkes_expected_capped_portfolio_loss(&p_sev_dt1, 1.0, cfg_auto).unwrap();
    assert!(cap_sev_dt1 > 0.0 && cap_sev_dt1 < jensen_bound);
    let exact_fixed_cond = |mu: f64, ell: f64, ka: f64, kd: f64| -> f64 {
        if mu > 180.0 {
            return kd - ka;
        }
        let n_lo = (ka / ell).floor() as usize;
        let n_hi = (kd / ell).ceil() as usize;
        let mut el = (kd - ka) * ql_math::incomplete_gamma_p((n_hi + 1) as f64, mu);
        for n in n_lo.max(1)..=n_hi {
            let payoff = (n as f64 * ell - ka).clamp(0.0, kd - ka);
            if payoff > 0.0 {
                let pm = (ql_math::incomplete_gamma_p(n as f64, mu)
                    - ql_math::incomplete_gamma_p((n + 1) as f64, mu))
                .max(0.0);
                el += pm * payoff;
            }
        }
        el
    };
    for (&(ka, kd), &el) in severe_tranches.iter().zip(els_sev_dt1.iter()) {
        let exact = exact_dz_shock_mixture_ref(1.0, 0.001, 5_000.0, |mu| {
            exact_fixed_cond(mu, 0.01, ka, kd)
        });
        let rel = (el - exact).abs() / exact;
        assert!(
            el > 0.0 && rel < 1e-4,
            "Severe shock DiscreteTable([0.01]) [{ka},{kd}]: got {el:.10e}, exact {exact:.10e}, rel={rel:.3e}"
        );
    }
    let exact_cap_dt1 = exact_dz_shock_mixture_ref(1.0, 0.001, 5_000.0, |mu| {
        exact_fixed_cond(mu, 0.01, 0.0, 1.0)
    });
    assert!(
        (cap_sev_dt1 - exact_cap_dt1).abs() / exact_cap_dt1 < 1e-4,
        "Severe shock DiscreteTable([0.01]) capped: got {cap_sev_dt1:.10e}, exact {exact_cap_dt1:.10e}"
    );

    // 3b. DiscreteTable([0.008, 0.012], [0.5, 0.5])
    let p_sev_dt2 = HawkesContagionParams {
        loss_distribution: HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.008, 0.012],
            probabilities: vec![0.5, 0.5],
        },
        ..p_sev_dt1.clone()
    };
    let els_sev_dt2 =
        hawkes_expected_tranche_losses_batch(&p_sev_dt2, 1.0, &severe_tranches, cfg_auto).unwrap();
    let cap_sev_dt2 = hawkes_expected_capped_portfolio_loss(&p_sev_dt2, 1.0, cfg_auto).unwrap();
    assert!(cap_sev_dt2 > 0.0 && cap_sev_dt2 < jensen_bound);
    for (&(ka, kd), &el) in severe_tranches.iter().zip(els_sev_dt2.iter()) {
        let exact = exact_dz_shock_mixture_ref(1.0, 0.001, 5_000.0, |mu| {
            if mu > 80.0 {
                kd - ka
            } else {
                exact_cp_two_point_discrete_tranche(mu, 0.008, 0.5, 0.012, 0.5, ka, kd)
            }
        });
        let rel = (el - exact).abs() / exact;
        assert!(
            el > 0.0 && rel < 1e-4,
            "Severe shock DiscreteTable([0.008,0.012]) [{ka},{kd}]: got {el:.10e}, exact {exact:.10e}, rel={rel:.3e}"
        );
    }
    let exact_cap_dt2 = exact_dz_shock_mixture_ref(1.0, 0.001, 5_000.0, |mu| {
        if mu > 200.0 {
            1.0
        } else {
            exact_cp_two_point_discrete_tranche(mu, 0.008, 0.5, 0.012, 0.5, 0.0, 1.0)
        }
    });
    assert!(
        (cap_sev_dt2 - exact_cap_dt2).abs() / exact_cap_dt2 < 1e-4,
        "Severe shock DiscreteTable([0.008,0.012]) capped: got {cap_sev_dt2:.10e}, exact {exact_cap_dt2:.10e}"
    );

    // 3c. Gamma(2.0, 0.005)
    let p_sev_gam = HawkesContagionParams {
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: 2.0,
            scale: 0.005,
        },
        ..p_sev_dt1
    };
    let els_sev_gam =
        hawkes_expected_tranche_losses_batch(&p_sev_gam, 1.0, &severe_tranches, cfg_auto).unwrap();
    let cap_sev_gam = hawkes_expected_capped_portfolio_loss(&p_sev_gam, 1.0, cfg_auto).unwrap();
    assert!(
        cap_sev_gam > 0.0 && cap_sev_gam < jensen_bound,
        "Severe shock Gamma(2, 0.005) capped {cap_sev_gam:.10e} must lie strictly below Jensen bound {jensen_bound:.10e}"
    );
    for (&(ka, kd), &el) in severe_tranches.iter().zip(els_sev_gam.iter()) {
        let exact = exact_dz_shock_mixture_ref(1.0, 0.001, 5_000.0, |mu| {
            if mu > 120.0 {
                kd - ka
            } else {
                exact_cp_gamma_tail_safe_tranche(mu, 2.0, 0.005, ka, kd)
            }
        });
        let rel = (el - exact).abs() / exact;
        assert!(
            el > 0.0 && rel < 1e-4,
            "Severe shock Gamma(2, 0.005) [{ka},{kd}]: got {el:.10e}, exact {exact:.10e}, rel={rel:.3e}"
        );
    }
    let exact_cap_gam = exact_dz_shock_mixture_ref(1.0, 0.001, 5_000.0, |mu| {
        if mu > 250.0 {
            1.0
        } else {
            exact_cp_gamma_tail_safe_tranche(mu, 2.0, 0.005, 0.0, 1.0)
        }
    });
    assert!(
        (cap_sev_gam - exact_cap_gam).abs() / exact_cap_gam < 1e-4,
        "Severe shock Gamma(2, 0.005) capped: got {cap_sev_gam:.10e}, exact {exact_cap_gam:.10e}"
    );

    // 4. Small-Lambda Fixed(0.40) (DampedCos) and DiscreteTable([0.40]) (Auto) on [0.23, 0.24] (< 1e-6).
    let exact_small = exact_compound_poisson_fixed_el(0.001, 0.40, 0.23, 0.24);
    for damping_alpha in [None, Some(0.2)] {
        let p_dt_sm = HawkesContagionParams::self_exciting_flat(
            0.01,
            1.0,
            0.01,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: vec![0.40],
                probabilities: vec![1.0],
            },
        );
        let p_fx_sm = HawkesContagionParams::self_exciting_flat(
            0.01,
            1.0,
            0.01,
            0.0,
            HawkesJumpDistribution::Fixed { loss: 0.40 },
        );
        let el_dt_sm = hawkes_expected_tranche_losses_batch(
            &p_dt_sm,
            0.10,
            &[(0.23, 0.24)],
            HawkesFourierConfig {
                damping_alpha,
                ..HawkesFourierConfig::default()
            },
        )
        .unwrap()[0];
        let el_fx_sm = hawkes_expected_tranche_losses_batch(
            &p_fx_sm,
            0.10,
            &[(0.23, 0.24)],
            HawkesFourierConfig {
                method: HawkesInversionMethod::DampedCos,
                damping_alpha,
                ..HawkesFourierConfig::default()
            },
        )
        .unwrap()[0];
        assert!(
            (el_dt_sm - exact_small).abs() / exact_small < 1e-6,
            "Small-Lambda DiscreteTable alpha={damping_alpha:?}: got {el_dt_sm:.12e}, exact {exact_small:.12e}"
        );
        assert!(
            (el_fx_sm - exact_small).abs() / exact_small < 1e-6,
            "Small-Lambda Fixed(DampedCos) alpha={damping_alpha:?}: got {el_fx_sm:.12e}, exact {exact_small:.12e}"
        );
    }
}

/// Tail-safe exact Compound-Poisson(mu) + Gamma(shape, beta) tranche EL for arbitrary `mu >= 0`.
fn exact_cp_gamma_any_mu(mu: f64, shape: f64, beta: f64, ka: f64, kd: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    let gamma_el = |a: f64| -> f64 {
        let (xa, xd) = (ka / beta, kd / beta);
        let qa = ql_math::incomplete_gamma_q(a, xa);
        let qd = ql_math::incomplete_gamma_q(a, xd);
        let qa1 = ql_math::incomplete_gamma_q(a + 1.0, xa);
        let qd1 = ql_math::incomplete_gamma_q(a + 1.0, xd);
        let mean = a * beta;
        if xa >= a + 1.0 {
            (mean * qa1 - ka * qa) - (mean * qd1 - kd * qd)
        } else {
            let pa1 = ql_math::incomplete_gamma_p(a + 1.0, xa);
            let pd1 = ql_math::incomplete_gamma_p(a + 1.0, xd);
            kd * qd - ka * qa + mean * (pd1 - pa1)
        }
    };
    let lo = if mu > 81.0 {
        (mu - 9.0 * mu.sqrt()).floor().max(1.0) as usize
    } else {
        1
    };
    let hi = (mu + 9.0 * mu.sqrt() + 35.0).ceil() as usize;
    let ln_mu = mu.ln();
    let mut ln_fact: f64 = (1..lo).map(|k| (k as f64).ln()).sum();
    let mut total = 0.0;
    for n in lo..=hi {
        ln_fact += (n as f64).ln();
        let log_w = -mu + n as f64 * ln_mu - ln_fact;
        if log_w < -60.0 {
            continue;
        }
        total += log_w.exp() * gamma_el(n as f64 * shape);
    }
    total
}

/// Exact Compound-Poisson(lam) tranche EL for a skewed table with one dominant atom `(l0, p0)`
/// and `m_tail` equal-probability atoms `l_j` with probability `(1 - p0) / m_tail` each,
/// evaluated by exact binomial split over `k` tail jumps (`k <= 4` covers `> 1 - 1e-10`).
fn exact_cp_skewed_table_el(
    lam: f64,
    l0: f64,
    p0_atom: f64,
    tail_losses: &[f64],
    ka: f64,
    kd: f64,
) -> f64 {
    let width = kd - ka;
    let q_tail = (1.0 - p0_atom) / tail_losses.len() as f64;
    let hi = (lam + 10.0 * lam.sqrt() + 30.0).ceil() as usize;
    let mut w_m = (-lam).exp();
    let mut total = 0.0;
    for m in 1..=hi {
        w_m *= lam / m as f64;
        if w_m < 1e-18 {
            continue;
        }
        let min_m = m as f64 * l0;
        if min_m >= kd {
            total += w_m * width;
            continue;
        }
        // k = 0 tail jumps
        let mut layer = p0_atom.powi(m as i32) * (min_m - ka).clamp(0.0, width);
        // k = 1 tail jump
        let c1 = m as f64 * p0_atom.powi((m - 1) as i32) * q_tail;
        let base1 = (m - 1) as f64 * l0;
        let mut s1 = 0.0;
        for &lt in tail_losses {
            s1 += (base1 + lt - ka).clamp(0.0, width);
        }
        layer += c1 * s1;
        // k = 2 tail jumps (exact for small tables, midpoint-mean for very large tables)
        if m >= 2 {
            let c2 = 0.5 * (m * (m - 1)) as f64 * p0_atom.powi((m - 2) as i32);
            let base2 = (m - 2) as f64 * l0;
            if tail_losses.len() <= 64 {
                let mut s2 = 0.0;
                for &l1 in tail_losses {
                    for &l2 in tail_losses {
                        s2 += (base2 + l1 + l2 - ka).clamp(0.0, width);
                    }
                }
                layer += c2 * q_tail * q_tail * s2;
            } else {
                let mean_t: f64 = tail_losses.iter().sum::<f64>() / tail_losses.len() as f64;
                layer +=
                    c2 * (1.0 - p0_atom).powi(2) * (base2 + 2.0 * mean_t - ka).clamp(0.0, width);
            }
        }
        // k >= 3 residual (mass <= 1e-5 for p0 = 0.99, m <= 12)
        if m >= 3 {
            let mut rem_p = 1.0
                - p0_atom.powi(m as i32)
                - m as f64 * p0_atom.powi((m - 1) as i32) * (1.0 - p0_atom)
                - 0.5
                    * (m * (m - 1)) as f64
                    * p0_atom.powi((m - 2) as i32)
                    * (1.0 - p0_atom).powi(2);
            rem_p = rem_p.max(0.0);
            let mean_t: f64 = tail_losses.iter().sum::<f64>() / tail_losses.len() as f64;
            layer += rem_p * ((m - 3) as f64 * l0 + 3.0 * mean_t - ka).clamp(0.0, width);
        }
        total += w_m * layer;
    }
    total
}

#[test]
fn small_shape_gamma_active_self_excitation_and_ad_parity() {
    let cfg = HawkesFourierConfig::default();
    let cfg_ref = HawkesFourierConfig {
        cos_terms: 16_384,
        ..HawkesFourierConfig::default()
    };
    let sched_1y = quarterly_schedule(1);
    let discount = HawkesDiscountCurve::FlatRate(0.03);

    // 1. Active self-excitation Gamma(0.5, 0.01) with n_branch = 0.85 (delta_self = 170.0) on [0.30, 1.0]:
    //    strictly positive fair spreads, positive monotone EL curves, and < 1e-3 error vs reference.
    for &lam in &[0.01_f64, 0.2, 1.0, 5.0] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            170.0,
            HawkesJumpDistribution::Gamma {
                shape: 0.5,
                scale: 0.01,
            },
        );
        let rep = price_hawkes_cdo_tranche(
            &p,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: 0.30,
                detachment: 1.0,
                tranche_notional: 1e7,
                running_spread: 0.0,
                upfront_fraction: 0.0,
                payment_times: sched_1y.clone(),
                accrual_fractions: Vec::new(),
                discount: discount.clone(),
            },
            cfg,
        )
        .unwrap();
        assert!(
            rep.fair_tranche_spread > 0.0 && rep.protection_leg_pv > 0.0,
            "Gamma(0.5) n_branch=0.85 lam={lam}: spread={:.6e}, pv={:.6e}",
            rep.fair_tranche_spread,
            rep.protection_leg_pv
        );
        let curve = &rep.expected_portfolio_tranche_loss_curve;
        assert!(
            curve.iter().all(|&x| x > 0.0) && curve.windows(2).all(|w| w[1] > w[0]),
            "Gamma(0.5) n_branch=0.85 lam={lam} EL curve must be strictly positive & increasing: {curve:?}"
        );
        let ref_1y =
            hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.30, 1.0)], cfg_ref).unwrap()[0];
        let rel = (curve[3] - ref_1y).abs() / ref_1y;
        assert!(
            rel < 1e-3,
            "Gamma(0.5) n_branch=0.85 lam={lam} T=1 EL mismatch: got={:.10e}, ref={:.10e}, rel={rel:.3e}",
            curve[3],
            ref_1y
        );
    }

    // 2. Extreme small-shape active self-excitation: Gamma(0.001, 0.01) lam=50 on [0.15, 0.30]
    //    and Gamma(0.1, 0.01) lam=5 on [0.30, 1.0] with n_branch = 0.85.
    for &(sh, lam, dself, ka, kd, tol) in &[
        (0.001_f64, 50.0, 85_000.0, 0.15, 0.30, 1e-3),
        (0.1, 5.0, 850.0, 0.30, 1.0, 5e-3),
    ] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            dself,
            HawkesJumpDistribution::Gamma {
                shape: sh,
                scale: 0.01,
            },
        );
        let el = hawkes_expected_tranche_losses_batch(&p, 1.0, &[(ka, kd)], cfg).unwrap()[0];
        let el_ref =
            hawkes_expected_tranche_losses_batch(&p, 1.0, &[(ka, kd)], cfg_ref).unwrap()[0];
        let rel = (el - el_ref).abs() / el_ref;
        assert!(
            el > 0.0 && rel < tol,
            "Gamma({sh}) lam={lam} n_branch=0.85 [{ka},{kd}]: got={el:.10e}, ref={el_ref:.10e}, rel={rel:.3e}"
        );
    }

    // 3. Piecewise baseline + active self-excitation Gamma(0.5, 0.01) Dual2 & TapeVar AD parity.
    let eval_f64 = |lam0: f64, dself: f64, sh: f64, sc: f64| -> f64 {
        let p = HawkesContagionParams {
            initial_intensity: lam0,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::piecewise(vec![0.5, 1.0], vec![0.8, 1.4]),
            self_excitation: dself,
            loss_distribution: HawkesJumpDistribution::Gamma {
                shape: sh,
                scale: sc,
            },
            ext_arrival_rate: 0.0,
            ext_excitation: 0.0,
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
        };
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.03, 0.15)], cfg).unwrap()[0]
    };
    let (lam0, dself, sh, sc) = (1.0, 170.0, 0.5, 0.01);
    let p_d2 = HawkesContagionParams {
        initial_intensity: Dual2::<4>::variable(lam0, 0),
        mean_reversion: Dual2::one(),
        baseline: PiecewiseBaselineIntensity::piecewise(
            vec![0.5, 1.0],
            vec![Dual2::from_value(0.8), Dual2::from_value(1.4)],
        ),
        self_excitation: Dual2::variable(dself, 1),
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: Dual2::variable(sh, 2),
            scale: Dual2::variable(sc, 3),
        },
        ext_arrival_rate: Dual2::zero(),
        ext_excitation: Dual2::zero(),
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: Dual2::one() },
    };
    let el_d2 = hawkes_expected_tranche_losses_batch(
        &p_d2,
        1.0,
        &[(Dual2::from_value(0.03), Dual2::from_value(0.15))],
        cfg,
    )
    .unwrap()[0];

    let steps = [1e-4, 1e-2, 1e-4, 1e-6];
    let f0 = eval_f64(lam0, dself, sh, sc);
    let fds = [
        (
            eval_f64(lam0 + steps[0], dself, sh, sc),
            eval_f64(lam0 - steps[0], dself, sh, sc),
        ),
        (
            eval_f64(lam0, dself + steps[1], sh, sc),
            eval_f64(lam0, dself - steps[1], sh, sc),
        ),
        (
            eval_f64(lam0, dself, sh + steps[2], sc),
            eval_f64(lam0, dself, sh - steps[2], sc),
        ),
        (
            eval_f64(lam0, dself, sh, sc + steps[3]),
            eval_f64(lam0, dself, sh, sc - steps[3]),
        ),
    ];
    for i in 0..4 {
        let fd1 = (fds[i].0 - fds[i].1) / (2.0 * steps[i]);
        let fd2 = (fds[i].0 - 2.0 * f0 + fds[i].1) / (steps[i] * steps[i]);
        let rel1 = (el_d2.d1[i] - fd1).abs() / fd1.abs().max(1e-12);
        let rel2 = (el_d2.d2[i][i] - fd2).abs() / fd2.abs().max(1e-10);
        assert!(
            rel1 < 1e-5 && rel2 < 5e-4,
            "Gamma(0.5) active self-ex param {i}: d1 ad={:.8e} fd={fd1:.8e} ({rel1:.2e}), d2 ad={:.8e} fd={fd2:.8e} ({rel2:.2e})",
            el_d2.d1[i],
            el_d2.d2[i][i]
        );
    }

    let _guard = TapeScope::guard_with_capacity(2_097_152);
    let (lam_tv, ds_tv, sh_tv, sc_tv) =
        TapeScope::with_active(|t| (t.input(lam0), t.input(dself), t.input(sh), t.input(sc)));
    let p_tv = HawkesContagionParams {
        initial_intensity: lam_tv,
        mean_reversion: TapeVar::one(),
        baseline: PiecewiseBaselineIntensity::piecewise(
            vec![0.5, 1.0],
            vec![TapeVar::from_f64(0.8), TapeVar::from_f64(1.4)],
        ),
        self_excitation: ds_tv,
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: sh_tv,
            scale: sc_tv,
        },
        ext_arrival_rate: TapeVar::zero(),
        ext_excitation: TapeVar::zero(),
        ext_shock_distribution: HawkesJumpDistribution::Fixed {
            loss: TapeVar::one(),
        },
    };
    let el_tv = hawkes_expected_tranche_losses_batch(
        &p_tv,
        1.0,
        &[(TapeVar::from_f64(0.03), TapeVar::from_f64(0.15))],
        cfg,
    )
    .unwrap()[0];
    let g = TapeScope::gradient_from(el_tv);
    for (i, v) in [lam_tv, ds_tv, sh_tv, sc_tv].into_iter().enumerate() {
        let rel = (g.gradient(v) - el_d2.d1[i]).abs() / el_d2.d1[i].abs().max(1e-12);
        assert!(
            rel < 1e-10,
            "Gamma(0.5) TapeVar vs Dual2 mismatch param {i}: rel={rel:.3e}"
        );
    }
}

#[test]
fn small_shape_gamma_high_intensity_and_severe_macro_shock_bursts() {
    let cfg = HawkesFourierConfig::default();
    let cdx_tranches = [
        (0.0, 0.03),
        (0.03, 0.07),
        (0.07, 0.15),
        (0.15, 0.30),
        (0.30, 1.0),
    ];

    // 1. High-intensity exogenous shocks (lam = 300, p0 <= 1e-120) with frequent shocks (rho=2, delta=0.5):
    //    all 5 CDX tranches strictly positive and matching exact/Rao-Blackwellized reference tightly.
    for &sh in &[1e-4_f64, 1e-3] {
        let p = HawkesContagionParams {
            initial_intensity: 300.0,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(300.0),
            self_excitation: 0.0,
            loss_distribution: HawkesJumpDistribution::Gamma {
                shape: sh,
                scale: 0.01,
            },
            ext_arrival_rate: 2.0,
            ext_excitation: 0.5,
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
        };
        let els = hawkes_expected_tranche_losses_batch(&p, 1.0, &cdx_tranches, cfg).unwrap();
        for (idx, (&(ka, kd), &el)) in cdx_tranches.iter().zip(els.iter()).enumerate() {
            assert!(
                el > 0.0 && el.is_finite(),
                "Frequent shock lam=300 sh={sh} [{ka},{kd}] must be > 0, got {el:.6e}"
            );
            // Mean integrated intensity = 300 + 2 * 0.5 * (1 - (1 - e^{-1})) = 300.3679;
            // tight comparison against exact Poisson(300.3679) on [0,0.03]..[0.07,0.15] (< 5e-4).
            if idx < 3 {
                let approx_exact =
                    exact_cp_gamma_any_mu(300.0 + (-1.0_f64).exp(), sh, 0.01, ka, kd);
                let rel = (el - approx_exact).abs() / approx_exact;
                assert!(
                    rel < 5e-4,
                    "Frequent shock lam=300 sh={sh} [{ka},{kd}]: got={el:.10e}, ref={approx_exact:.10e}, rel={rel:.3e}"
                );
            }
        }
    }

    // 2. Rare severe macro shocks (rho=0.001, delta=5_000, scale=0.01) across lam in {0.01, 1, 50, 300}
    //    and shape in {1e-4, 1e-3}: all 5 CDX tranches strictly positive & < 1e-3 on active tranches.
    for &(lam, sh) in &[
        (0.01_f64, 1e-4_f64),
        (1.0, 1e-4),
        (50.0, 1e-4),
        (300.0, 1e-4),
        (300.0, 1e-3),
    ] {
        let p = HawkesContagionParams {
            initial_intensity: lam,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(lam),
            self_excitation: 0.0,
            loss_distribution: HawkesJumpDistribution::Gamma {
                shape: sh,
                scale: 0.01,
            },
            ext_arrival_rate: 0.001,
            ext_excitation: 5_000.0,
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
        };
        let els = hawkes_expected_tranche_losses_batch(&p, 1.0, &cdx_tranches, cfg).unwrap();
        for (idx, (&(ka, kd), &el)) in cdx_tranches.iter().zip(els.iter()).enumerate() {
            assert!(
                el > 0.0 && el.is_finite(),
                "Severe shock lam={lam} sh={sh} [{ka},{kd}] must be > 0, got {el:.6e}"
            );
            if idx < 3 || (sh >= 1e-3 && idx == 3) {
                let exact = exact_dz_shock_mixture_ref(lam, 0.001, 5_000.0, |mu| {
                    exact_cp_gamma_any_mu(mu, sh, 0.01, ka, kd)
                });
                let rel = (el - exact).abs() / exact;
                assert!(
                    rel < 1e-3,
                    "Severe shock lam={lam} sh={sh} [{ka},{kd}]: got={el:.10e}, exact={exact:.10e}, rel={rel:.3e}"
                );
            }
        }
    }

    // 3. Dual AD w.r.t. (ext_arrival_rate, ext_excitation, shape) on severe macro-shock Gamma(1e-4, 0.01).
    let eval_sev = |rho: f64, dext: f64, sh: f64| -> f64 {
        let p = HawkesContagionParams {
            initial_intensity: 1.0,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(1.0),
            self_excitation: 0.0,
            loss_distribution: HawkesJumpDistribution::Gamma {
                shape: sh,
                scale: 0.01,
            },
            ext_arrival_rate: rho,
            ext_excitation: dext,
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
        };
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.0, 0.03)], cfg).unwrap()[0]
    };
    let p_sev_d = HawkesContagionParams {
        initial_intensity: Dual::<3>::one(),
        mean_reversion: Dual::one(),
        baseline: PiecewiseBaselineIntensity::constant(Dual::one()),
        self_excitation: Dual::zero(),
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: Dual::variable(1e-4, 2),
            scale: Dual::from_value(0.01),
        },
        ext_arrival_rate: Dual::variable(0.001, 0),
        ext_excitation: Dual::variable(5_000.0, 1),
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: Dual::one() },
    };
    let el_sev_d = hawkes_expected_tranche_losses_batch(
        &p_sev_d,
        1.0,
        &[(Dual::zero(), Dual::from_value(0.03))],
        cfg,
    )
    .unwrap()[0];
    let fd_rho =
        (eval_sev(0.001 + 1e-6, 5_000.0, 1e-4) - eval_sev(0.001 - 1e-6, 5_000.0, 1e-4)) / 2e-6;
    let fd_dext =
        (eval_sev(0.001, 5_000.0 + 1.0, 1e-4) - eval_sev(0.001, 5_000.0 - 1.0, 1e-4)) / 2.0;
    let fd_sh =
        (eval_sev(0.001, 5_000.0, 1e-4 + 1e-7) - eval_sev(0.001, 5_000.0, 1e-4 - 1e-7)) / 2e-7;
    for (idx, (ad, fd)) in [
        (el_sev_d.d[0], fd_rho),
        (el_sev_d.d[1], fd_dext),
        (el_sev_d.d[2], fd_sh),
    ]
    .into_iter()
    .enumerate()
    {
        let rel = (ad - fd).abs() / fd.abs().max(1e-12);
        assert!(
            rel < 1e-4,
            "Severe shock Gamma(1e-4) Dual param {idx}: ad={ad:.8e}, fd={fd:.8e}, rel={rel:.3e}"
        );
    }
}

#[test]
fn skewed_discrete_table_sparse_atoms_and_zero_intensity_dual2_curvature() {
    let cfg = HawkesFourierConfig::default();

    // 1. 35-atom skewed DiscreteTable on [0.001, 0.005] at lam = 0.1 and lam = 1.0 (< 1e-4).
    let mut losses_35 = Vec::with_capacity(35);
    let mut probs_35 = Vec::with_capacity(35);
    losses_35.push(0.0005);
    probs_35.push(0.99);
    for j in 1..=34usize {
        losses_35.push(0.0005 + 1.3e-5 * j as f64);
        probs_35.push(0.01 / 34.0);
    }
    for &lam in &[0.1_f64, 1.0] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: losses_35.clone(),
                probabilities: probs_35.clone(),
            },
        );
        let el = hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.001, 0.005)], cfg).unwrap()[0];
        let exact = exact_cp_skewed_table_el(lam, 0.0005, 0.99, &losses_35[1..], 0.001, 0.005);
        let rel = (el - exact).abs() / exact;
        assert!(
            rel < 1e-4,
            "35-atom skewed DiscreteTable lam={lam}: got={el:.10e}, exact={exact:.10e}, rel={rel:.3e}"
        );
    }

    // 2. Oversized (> 4_096 atoms) skewed DiscreteTable (4_200 atoms) on [0.001, 0.005] at lam = 0.1 and 1.0 (< 1e-4).
    let n_tail = 4_199usize;
    let mut losses_big = Vec::with_capacity(n_tail + 1);
    let mut probs_big = Vec::with_capacity(n_tail + 1);
    losses_big.push(0.0005);
    probs_big.push(0.99);
    for j in 1..=n_tail {
        losses_big.push(0.0005 + 1.0e-7 * j as f64);
        probs_big.push(0.01 / n_tail as f64);
    }
    for &lam in &[0.1_f64, 1.0] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: losses_big.clone(),
                probabilities: probs_big.clone(),
            },
        );
        let el = hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.001, 0.005)], cfg).unwrap()[0];
        let exact = exact_cp_skewed_table_el(lam, 0.0005, 0.99, &losses_big[1..], 0.001, 0.005);
        let rel = (el - exact).abs() / exact;
        assert!(
            rel < 1e-4,
            "4200-atom skewed DiscreteTable lam={lam}: got={el:.10e}, exact={exact:.10e}, rel={rel:.3e}"
        );
    }

    // 3. Zero-intensity Dual2 curvature & TapeVar gradient on 300-atom uniform DiscreteTable.
    let n_unif = 300usize;
    let losses_u: Vec<f64> = (0..n_unif).map(|j| 0.01 + 1e-4 * j as f64).collect();
    let probs_u = vec![1.0 / n_unif as f64; n_unif];
    let (ka, kd) = (0.015, 0.035);
    let width = kd - ka;
    let e_pay1: f64 = losses_u
        .iter()
        .map(|&l| (l - ka).clamp(0.0, width))
        .sum::<f64>()
        / n_unif as f64;
    let mut e_pay2 = 0.0;
    for &l1 in &losses_u {
        for &l2 in &losses_u {
            e_pay2 += (l1 + l2 - ka).clamp(0.0, width);
        }
    }
    e_pay2 /= (n_unif * n_unif) as f64;
    let b_int = 1.0 - (-1.0_f64).exp();
    let exact_d1 = b_int * e_pay1;
    let exact_d2 = b_int * b_int * (e_pay2 - 2.0 * e_pay1);

    let p_zero_d2 = HawkesContagionParams::self_exciting_flat(
        Dual2::<1>::variable(0.0, 0),
        Dual2::one(),
        Dual2::zero(),
        Dual2::zero(),
        HawkesJumpDistribution::DiscreteTable {
            losses: losses_u.iter().copied().map(Dual2::from_value).collect(),
            probabilities: probs_u.iter().copied().map(Dual2::from_value).collect(),
        },
    );
    let el_zero_d2 = hawkes_expected_tranche_losses_batch(
        &p_zero_d2,
        1.0,
        &[(Dual2::from_value(ka), Dual2::from_value(kd))],
        cfg,
    )
    .unwrap()[0];
    assert!(
        el_zero_d2.val().abs() < 1e-15,
        "Zero-intensity primal EL must be 0, got {:.3e}",
        el_zero_d2.val()
    );
    let rel_d1 = (el_zero_d2.d1[0] - exact_d1).abs() / exact_d1.abs();
    let abs_d2 = (el_zero_d2.d2[0][0] - exact_d2).abs();
    let rel_d2 = abs_d2 / exact_d2.abs();
    assert!(
        rel_d1 < 1e-8 && abs_d2 < 1e-6 && rel_d2 < 1e-4,
        "Zero-intensity Dual2 mismatch: d1 ad={:.10e} exact={exact_d1:.10e} ({rel_d1:.2e}), d2 ad={:.10e} exact={exact_d2:.10e} (abs={abs_d2:.2e}, rel={rel_d2:.2e})",
        el_zero_d2.d1[0],
        el_zero_d2.d2[0][0]
    );
    // Forward 2nd-order finite difference at lambda_0 = 0 matches Dual2 curvature tightly.
    let eval_unif = |lam0: f64| -> f64 {
        let p = HawkesContagionParams::self_exciting_flat(
            lam0,
            1.0,
            0.0,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: losses_u.clone(),
                probabilities: probs_u.clone(),
            },
        );
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(ka, kd)], cfg).unwrap()[0]
    };
    let h0 = 1e-3;
    let fd_d2 = (-eval_unif(3.0 * h0) + 4.0 * eval_unif(2.0 * h0) - 5.0 * eval_unif(h0)
        + 2.0 * eval_unif(0.0))
        / (h0 * h0);
    let fd_rel = (el_zero_d2.d2[0][0] - fd_d2).abs() / fd_d2.abs();
    assert!(
        fd_rel < 1e-4,
        "Zero-intensity Dual2 vs forward FD d2: ad={:.10e}, fd={fd_d2:.10e}, rel={fd_rel:.2e}",
        el_zero_d2.d2[0][0]
    );

    // 4. Dual AD w.r.t. dominant atom loss on 35-atom skewed DiscreteTable at smooth interior point l0 = 0.00052
    //    (sparse atoms active at m >= 3).
    let l0_smooth = 0.00052;
    let eval_sk = |l0: f64| -> f64 {
        let mut ls = losses_35.clone();
        ls[0] = l0;
        let p = HawkesContagionParams::self_exciting_flat(
            1.0,
            1.0,
            1.0,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: ls,
                probabilities: probs_35.clone(),
            },
        );
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.001, 0.005)], cfg).unwrap()[0]
    };
    let mut ls_d: Vec<Dual<1>> = losses_35.iter().copied().map(Dual::from_value).collect();
    ls_d[0] = Dual::variable(l0_smooth, 0);
    let p_sk_d = HawkesContagionParams::self_exciting_flat(
        Dual::one(),
        Dual::one(),
        Dual::one(),
        Dual::zero(),
        HawkesJumpDistribution::DiscreteTable {
            losses: ls_d,
            probabilities: probs_35.iter().copied().map(Dual::from_value).collect(),
        },
    );
    let el_sk_d = hawkes_expected_tranche_losses_batch(
        &p_sk_d,
        1.0,
        &[(Dual::from_value(0.001), Dual::from_value(0.005))],
        cfg,
    )
    .unwrap()[0];
    let h_l0 = 1e-7;
    let fd_l0 = (eval_sk(l0_smooth + h_l0) - eval_sk(l0_smooth - h_l0)) / (2.0 * h_l0);
    let rel_l0 = (el_sk_d.d[0] - fd_l0).abs() / fd_l0.abs();
    assert!(
        rel_l0 < 1e-4,
        "35-atom skewed DiscreteTable Dual d/d(l0): ad={:.8e}, fd={fd_l0:.8e}, rel={rel_l0:.2e}",
        el_sk_d.d[0]
    );

    let _guard = TapeScope::guard_with_capacity(524_288);
    let lam_tv = TapeScope::with_active(|t| t.input(0.0));
    let p_zero_tv = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        TapeVar::one(),
        TapeVar::zero(),
        TapeVar::zero(),
        HawkesJumpDistribution::DiscreteTable {
            losses: losses_u.iter().copied().map(TapeVar::from_f64).collect(),
            probabilities: probs_u.iter().copied().map(TapeVar::from_f64).collect(),
        },
    );
    let el_zero_tv = hawkes_expected_tranche_losses_batch(
        &p_zero_tv,
        1.0,
        &[(TapeVar::from_f64(ka), TapeVar::from_f64(kd))],
        cfg,
    )
    .unwrap()[0];
    let g_zero = TapeScope::gradient_from(el_zero_tv).gradient(lam_tv);
    assert!(
        (g_zero - el_zero_d2.d1[0]).abs() < 1e-12 * exact_d1.abs(),
        "Zero-intensity TapeVar vs Dual2 d1 mismatch: tv={g_zero:.10e}, d2={:.10e}",
        el_zero_d2.d1[0]
    );
}

#[test]
fn gamma_shape_continuity_exponential_parity_and_explicit_cos_terms() {
    let cfg = HawkesFourierConfig::default();
    let sched_6m = vec![0.25, 0.50];
    let sched_1y = quarterly_schedule(1);
    let discount = HawkesDiscountCurve::FlatRate(0.03);
    let make_spec = |times: Vec<f64>| HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: 0.30,
        detachment: 1.00,
        tranche_notional: 1e7,
        running_spread: 0.0,
        upfront_fraction: 0.0,
        payment_times: times,
        accrual_fractions: Vec::new(),
        discount: discount.clone(),
    };

    // 1. Smooth continuity across shape = 1.05 (eta = 0.85, scale = 0.01) & fixed delta_self = 80.
    for &lam in &[0.01_f64, 0.2, 1.0] {
        let mut els_cross = [0.0_f64; 2];
        for (idx, &sh) in [1.049_999_f64, 1.050_001].iter().enumerate() {
            let dself = 0.85 / (sh * 0.01);
            let p = HawkesContagionParams::self_exciting_flat(
                lam,
                1.0,
                lam,
                dself,
                HawkesJumpDistribution::Gamma {
                    shape: sh,
                    scale: 0.01,
                },
            );
            let rep_6m = price_hawkes_cdo_tranche(&p, &make_spec(sched_6m.clone()), cfg).unwrap();
            let rep_1y = price_hawkes_cdo_tranche(&p, &make_spec(sched_1y.clone()), cfg).unwrap();
            assert!(
                rep_6m.fair_tranche_spread > 0.0 && rep_1y.fair_tranche_spread > 0.0,
                "Gamma({sh}) lam={lam}: spreads must be > 0, got 6M={:.6e}, 1Y={:.6e}",
                rep_6m.fair_tranche_spread,
                rep_1y.fair_tranche_spread
            );
            let curve = &rep_1y.expected_portfolio_tranche_loss_curve;
            assert!(
                curve.iter().all(|&x| x > 0.0) && curve.windows(2).all(|w| w[1] > w[0]),
                "Gamma({sh}) lam={lam} curve must be strictly positive & increasing: {curve:?}"
            );
            els_cross[idx] = curve[3];
        }
        let rel_step = (els_cross[1] - els_cross[0]).abs() / els_cross[0];
        assert!(
            rel_step < 1e-4,
            "Discontinuity across shape=1.05 at lam={lam}: lo={:.10e}, hi={:.10e}, rel={rel_step:.3e}",
            els_cross[0],
            els_cross[1]
        );

        // Fixed delta_self = 80: FD dEL/dk across 1.05 +/- 1e-6 and 1.05 +/- 1e-4 agree smoothly with Dual AD.
        let eval_k = |k: f64| -> f64 {
            let p = HawkesContagionParams::self_exciting_flat(
                lam,
                1.0,
                lam,
                80.0,
                HawkesJumpDistribution::Gamma {
                    shape: k,
                    scale: 0.01,
                },
            );
            hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.30, 1.00)], cfg).unwrap()[0]
        };
        let fd_dk_fine = (eval_k(1.05 + 1e-6) - eval_k(1.05 - 1e-6)) / 2e-6;
        let fd_dk_std = (eval_k(1.05 + 1e-4) - eval_k(1.05 - 1e-4)) / 2e-4;
        let p_dual = HawkesContagionParams::self_exciting_flat(
            Dual::<1>::from_value(lam),
            Dual::one(),
            Dual::from_value(lam),
            Dual::from_value(80.0),
            HawkesJumpDistribution::Gamma {
                shape: Dual::variable(1.05, 0),
                scale: Dual::from_value(0.01),
            },
        );
        let ad_dk = hawkes_expected_tranche_losses_batch(
            &p_dual,
            1.0,
            &[(Dual::from_value(0.30), Dual::from_value(1.00))],
            cfg,
        )
        .unwrap()[0]
            .d[0];
        let rel_fine = (ad_dk - fd_dk_fine).abs() / ad_dk.abs().max(1e-18);
        let rel_std = (ad_dk - fd_dk_std).abs() / ad_dk.abs().max(1e-18);
        assert!(
            ad_dk > 0.0 && fd_dk_fine > 0.0 && rel_fine < 5e-3 && rel_std < 1e-4,
            "shape=1.05 FD vs Dual dEL/dk lam={lam}: ad={ad_dk:.8e}, fd(1e-6)={fd_dk_fine:.8e} ({rel_fine:.2e}), fd(1e-4)={fd_dk_std:.8e} ({rel_std:.2e})"
        );

        // Higher shapes (1.5, 2.0) also stay strictly positive & monotone.
        for &sh in &[1.5_f64, 2.0] {
            let p = HawkesContagionParams::self_exciting_flat(
                lam,
                1.0,
                lam,
                0.85 / (sh * 0.01),
                HawkesJumpDistribution::Gamma {
                    shape: sh,
                    scale: 0.01,
                },
            );
            let rep_6m = price_hawkes_cdo_tranche(&p, &make_spec(sched_6m.clone()), cfg).unwrap();
            let rep_1y = price_hawkes_cdo_tranche(&p, &make_spec(sched_1y.clone()), cfg).unwrap();
            let curve = &rep_1y.expected_portfolio_tranche_loss_curve;
            assert!(
                rep_6m.fair_tranche_spread > 0.0
                    && rep_1y.fair_tranche_spread > 0.0
                    && curve.iter().all(|&x| x > 0.0)
                    && curve.windows(2).all(|w| w[1] > w[0]),
                "Gamma({sh}) lam={lam}: 6M={:.4e}, 1Y={:.4e}, curve={curve:?}",
                rep_6m.fair_tranche_spread,
                rep_1y.fair_tranche_spread
            );
        }

        // 2. Exponential(0.01) matches Gamma(1.0, 0.01) identically (< 1e-12).
        let p_exp = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            85.0,
            HawkesJumpDistribution::Exponential { mean: 0.01 },
        );
        let p_gam = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            85.0,
            HawkesJumpDistribution::Gamma {
                shape: 1.0,
                scale: 0.01,
            },
        );
        let r_exp_6m = price_hawkes_cdo_tranche(&p_exp, &make_spec(sched_6m.clone()), cfg).unwrap();
        let r_gam_6m = price_hawkes_cdo_tranche(&p_gam, &make_spec(sched_6m.clone()), cfg).unwrap();
        let r_exp_1y = price_hawkes_cdo_tranche(&p_exp, &make_spec(sched_1y.clone()), cfg).unwrap();
        let r_gam_1y = price_hawkes_cdo_tranche(&p_gam, &make_spec(sched_1y.clone()), cfg).unwrap();
        assert!(
            r_exp_6m.fair_tranche_spread > 0.0
                && r_exp_1y.fair_tranche_spread > 0.0
                && r_exp_1y
                    .expected_portfolio_tranche_loss_curve
                    .iter()
                    .all(|&x| x > 0.0)
                && r_exp_1y
                    .expected_portfolio_tranche_loss_curve
                    .windows(2)
                    .all(|w| w[1] > w[0]),
            "Exponential(0.01) lam={lam}: 6M={:.4e}, curve={:?}",
            r_exp_6m.fair_tranche_spread,
            r_exp_1y.expected_portfolio_tranche_loss_curve
        );
        let diff_6m = (r_exp_6m.fair_tranche_spread - r_gam_6m.fair_tranche_spread).abs();
        let diff_1y = (r_exp_1y.fair_tranche_spread - r_gam_1y.fair_tranche_spread).abs();
        assert!(
            diff_6m <= 1e-16 + 1e-12 * r_gam_6m.fair_tranche_spread.abs()
                && diff_1y <= 1e-16 + 1e-12 * r_gam_1y.fair_tranche_spread.abs(),
            "Exponential vs Gamma(1.0) mismatch lam={lam}: diff_6m={diff_6m:.3e} (gam={:.4e}), diff_1y={diff_1y:.3e} (gam={:.4e})",
            r_gam_6m.fair_tranche_spread,
            r_gam_1y.fair_tranche_spread
        );
        for (i, (&e, &g)) in r_exp_1y
            .expected_portfolio_tranche_loss_curve
            .iter()
            .zip(r_gam_1y.expected_portfolio_tranche_loss_curve.iter())
            .enumerate()
        {
            let diff = (e - g).abs();
            assert!(
                diff <= 1e-16 + 1e-12 * g.abs(),
                "Exponential vs Gamma(1.0) pillar {i} lam={lam}: diff={diff:.3e}, gam={g:.4e}"
            );
        }
    }

    // Dual AD parity: Exponential d/d(mean) matches Gamma(1.0, scale) d/d(scale) identically.
    let p_exp_d = HawkesContagionParams::self_exciting_flat(
        Dual::<1>::one(),
        Dual::one(),
        Dual::one(),
        Dual::from_value(85.0),
        HawkesJumpDistribution::Exponential {
            mean: Dual::variable(0.01, 0),
        },
    );
    let p_gam_d = HawkesContagionParams::self_exciting_flat(
        Dual::<1>::one(),
        Dual::one(),
        Dual::one(),
        Dual::from_value(85.0),
        HawkesJumpDistribution::Gamma {
            shape: Dual::one(),
            scale: Dual::variable(0.01, 0),
        },
    );
    let el_exp_d = hawkes_expected_tranche_losses_batch(
        &p_exp_d,
        1.0,
        &[(Dual::from_value(0.30), Dual::from_value(1.00))],
        cfg,
    )
    .unwrap()[0];
    let el_gam_d = hawkes_expected_tranche_losses_batch(
        &p_gam_d,
        1.0,
        &[(Dual::from_value(0.30), Dual::from_value(1.00))],
        cfg,
    )
    .unwrap()[0];
    assert!(
        (el_exp_d.val() - el_gam_d.val()).abs() <= 1e-16 + 1e-12 * el_gam_d.val().abs()
            && (el_exp_d.d[0] - el_gam_d.d[0]).abs() <= 1e-14 + 1e-10 * el_gam_d.d[0].abs(),
        "Exponential vs Gamma(1.0) Dual mismatch: exp={el_exp_d:?}, gam={el_gam_d:?}"
    );

    // 3. Explicit cfg.cos_terms above automatic cap is honored (not silently clamped down).
    let p_hi = HawkesContagionParams::self_exciting_flat(
        0.01,
        1.0,
        0.01,
        85_000.0,
        HawkesJumpDistribution::Gamma {
            shape: 1e-3,
            scale: 0.01,
        },
    );
    let el_8k = hawkes_expected_tranche_losses_batch(
        &p_hi,
        1.0,
        &[(0.30, 1.00)],
        HawkesFourierConfig {
            cos_terms: 8_192,
            ..cfg
        },
    )
    .unwrap()[0];
    let el_16k = hawkes_expected_tranche_losses_batch(
        &p_hi,
        1.0,
        &[(0.30, 1.00)],
        HawkesFourierConfig {
            cos_terms: 16_384,
            ..cfg
        },
    )
    .unwrap()[0];
    assert!(
        el_16k > 0.0 && (el_16k - el_8k).abs() > 0.0,
        "Explicit cos_terms=16_384 must be honored above auto cap: el_8k={el_8k:.12e}, el_16k={el_16k:.12e}"
    );
}

/// Exact Compound-Poisson(lam) tranche EL for a uniform arithmetic-progression discrete table
/// `losses[j] = l_min + step * j` (`j = 0..n`), via exact prefix-sum convolution of DiscreteUniform(0..n).
fn exact_cp_uniform_grid_el(lam: f64, l_min: f64, step: f64, n: usize, ka: f64, kd: f64) -> f64 {
    let width = kd - ka;
    let hi = (lam + 10.0 * lam.sqrt() + 30.0).ceil() as usize;
    let inv_n = 1.0 / n as f64;
    let mut w_m = (-lam).exp();
    let mut pmf = vec![1.0_f64];
    let mut total = 0.0;
    for m in 1..=hi {
        w_m *= lam / m as f64;
        if w_m < 1e-18 && (m as f64) > lam {
            break;
        }
        let min_m = m as f64 * l_min;
        if min_m >= kd {
            total += w_m * width;
            continue;
        }
        // Convolve pmf with Uniform{0..n-1} in O(len + n) via running window sum.
        let new_len = pmf.len() + n - 1;
        let mut next = vec![0.0_f64; new_len];
        let mut win = 0.0_f64;
        for k in 0..new_len {
            if k < pmf.len() {
                win += pmf[k];
            }
            if k >= n {
                win -= pmf[k - n];
            }
            next[k] = win * inv_n;
        }
        pmf = next;
        let mut layer_el = 0.0;
        for (k, &pk) in pmf.iter().enumerate() {
            let loss = min_m + step * k as f64;
            if loss > ka {
                layer_el += pk * (loss - ka).min(width);
            }
        }
        total += w_m * layer_el;
    }
    total
}

#[test]
fn uniform_large_discrete_table_scale_proportional_domain_and_coarse_cv() {
    let cfg = HawkesFourierConfig::default();

    // 1. 4,200-obligor uniform DiscreteTable on [1.20 / 4200, 5.0 / 4200] at lam in {0.1, 0.5, 1.0}.
    let n = 4_200usize;
    let l_min_pool = 0.595 / n as f64;
    let step_pool = (0.01 / (n - 1) as f64) / n as f64;
    let losses_pool: Vec<f64> = (0..n).map(|j| l_min_pool + step_pool * j as f64).collect();
    let probs_pool = vec![1.0 / n as f64; n];
    let (ka_pool, kd_pool) = (1.20 / n as f64, 5.0 / n as f64);
    for &lam in &[0.1_f64, 0.5, 1.0] {
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: losses_pool.clone(),
                probabilities: probs_pool.clone(),
            },
        );
        let el =
            hawkes_expected_tranche_losses_batch(&p, 1.0, &[(ka_pool, kd_pool)], cfg).unwrap()[0];
        let exact = exact_cp_uniform_grid_el(lam, l_min_pool, step_pool, n, ka_pool, kd_pool);
        let rel = (el - exact).abs() / exact;
        assert!(
            rel < 1e-3,
            "4200-obligor uniform pool lam={lam}: got={el:.10e}, exact={exact:.10e}, rel={rel:.3e}"
        );
    }

    // 2. 4,200-atom uniform cluster (0.0005 + 1e-9 * j) on [0.001, 0.005] at lam = 0.1
    //    and on [0.0096, 0.03] at lam = 10.0.
    let losses_cl: Vec<f64> = (0..n).map(|j| 0.0005 + 1e-9 * j as f64).collect();
    for &(lam_cl, ka_cl, kd_cl) in &[(0.1_f64, 0.001_f64, 0.005_f64), (10.0, 0.0096, 0.03)] {
        let p_cl = HawkesContagionParams::self_exciting_flat(
            lam_cl,
            1.0,
            lam_cl,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: losses_cl.clone(),
                probabilities: probs_pool.clone(),
            },
        );
        let el_cl =
            hawkes_expected_tranche_losses_batch(&p_cl, 1.0, &[(ka_cl, kd_cl)], cfg).unwrap()[0];
        let exact_cl = exact_cp_uniform_grid_el(lam_cl, 0.0005, 1e-9, n, ka_cl, kd_cl);
        let rel_cl = (el_cl - exact_cl).abs() / exact_cl;
        assert!(
            rel_cl < 1e-3,
            "4200-atom cluster [{ka_cl}, {kd_cl}] lam={lam_cl}: got={el_cl:.10e}, exact={exact_cl:.10e}, rel={rel_cl:.3e}"
        );
    }

    // 3. Dual & TapeVar AD w.r.t. intensity and obligor loss on 4,200-obligor uniform pool (coarse quantile CV active).
    let ka_smooth = 1.25 / n as f64;
    let eval_pool = |lam: f64, shift: f64, ka: f64| -> f64 {
        let ls: Vec<f64> = losses_pool.iter().map(|&x| x + shift).collect();
        let p = HawkesContagionParams::self_exciting_flat(
            lam,
            1.0,
            lam,
            0.0,
            HawkesJumpDistribution::DiscreteTable {
                losses: ls,
                probabilities: probs_pool.clone(),
            },
        );
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(ka, kd_pool)], cfg).unwrap()[0]
    };
    let p_pool_d = HawkesContagionParams::self_exciting_flat(
        Dual::<2>::variable(0.5, 0),
        Dual::one(),
        Dual::variable(0.5, 0),
        Dual::zero(),
        HawkesJumpDistribution::DiscreteTable {
            losses: losses_pool.iter().map(|&x| Dual::variable(x, 1)).collect(),
            probabilities: probs_pool.iter().copied().map(Dual::from_value).collect(),
        },
    );
    let els_pool_d = hawkes_expected_tranche_losses_batch(
        &p_pool_d,
        1.0,
        &[
            (Dual::from_value(ka_pool), Dual::from_value(kd_pool)),
            (Dual::from_value(ka_smooth), Dual::from_value(kd_pool)),
        ],
        cfg,
    )
    .unwrap();
    let fd_lam = (eval_pool(0.5 + 1e-5, 0.0, ka_pool) - eval_pool(0.5 - 1e-5, 0.0, ka_pool)) / 2e-5;
    let fd_sh_smooth = (eval_pool(0.5, 1e-7, ka_smooth) - eval_pool(0.5, -1e-7, ka_smooth)) / 2e-7;
    let rel_lam = (els_pool_d[0].d[0] - fd_lam).abs() / fd_lam.abs();
    let rel_sh = (els_pool_d[1].d[1] - fd_sh_smooth).abs() / fd_sh_smooth.abs();
    assert!(
        rel_lam < 1e-6 && rel_sh < 1e-4,
        "4200-obligor uniform pool Dual: dlam rel={rel_lam:.3e}, dloss(smooth) rel={rel_sh:.3e}"
    );
    let el_pool_d = els_pool_d[0];
    let _guard = TapeScope::guard_with_capacity(524_288);
    let lam_tv = TapeScope::with_active(|t| t.input(0.5));
    let p_pool_tv = HawkesContagionParams::self_exciting_flat(
        lam_tv,
        TapeVar::one(),
        lam_tv,
        TapeVar::zero(),
        HawkesJumpDistribution::DiscreteTable {
            losses: losses_pool.iter().copied().map(TapeVar::from_f64).collect(),
            probabilities: probs_pool.iter().copied().map(TapeVar::from_f64).collect(),
        },
    );
    let el_pool_tv = hawkes_expected_tranche_losses_batch(
        &p_pool_tv,
        1.0,
        &[(TapeVar::from_f64(ka_pool), TapeVar::from_f64(kd_pool))],
        cfg,
    )
    .unwrap()[0];
    let g_lam = TapeScope::gradient_from(el_pool_tv).gradient(lam_tv);
    assert!(
        (g_lam - el_pool_d.d[0]).abs() < 1e-10 * el_pool_d.d[0].abs(),
        "4200-obligor TapeVar vs Dual mismatch: tv={g_lam:.10e}, dual={:.10e}",
        el_pool_d.d[0]
    );
}

#[test]
fn severe_macro_shock_general_shocks_and_branching_amplification() {
    let cfg = HawkesFourierConfig::default();
    let sched_1y = quarterly_schedule(1);
    let discount = HawkesDiscountCurve::FlatRate(0.03);
    let make_spec = |ka: f64, kd: f64| HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: ka,
        detachment: kd,
        tranche_notional: 1e7,
        running_spread: 0.0,
        upfront_fraction: 0.0,
        payment_times: sched_1y.clone(),
        accrual_fractions: Vec::new(),
        discount: discount.clone(),
    };

    // 1. Fixed(1.0) severe macro shock + active self-excitation (eta in {0.5, 0.85}, shape in {1e-4, 1e-3}).
    let cfg_ref = HawkesFourierConfig {
        cos_terms: 16_384,
        ..cfg
    };
    for &sh in &[1e-4_f64, 1e-3] {
        for &eta in &[0.5_f64, 0.85] {
            let dself = eta / (sh * 0.01);
            let p = HawkesContagionParams {
                initial_intensity: 1.0,
                mean_reversion: 1.0,
                baseline: PiecewiseBaselineIntensity::constant(1.0),
                self_excitation: dself,
                loss_distribution: HawkesJumpDistribution::Gamma {
                    shape: sh,
                    scale: 0.01,
                },
                ext_arrival_rate: 0.001,
                ext_excitation: 5_000.0,
                ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 1.0 },
            };
            for &(ka, kd) in &[(0.15_f64, 0.30_f64), (0.30, 1.00)] {
                let rep = price_hawkes_cdo_tranche(&p, &make_spec(ka, kd), cfg).unwrap();
                let curve = &rep.expected_portfolio_tranche_loss_curve;
                assert!(
                    rep.fair_tranche_spread > 0.0 && rep.protection_leg_pv > 0.0,
                    "Severe shock Fixed(1) sh={sh} eta={eta} [{ka},{kd}]: spread={:.6e}, curve={curve:?}",
                    rep.fair_tranche_spread
                );
                assert!(
                    curve.iter().all(|&x| x > 0.0) && curve.windows(2).all(|w| w[1] > w[0]),
                    "Severe shock Fixed(1) sh={sh} eta={eta} [{ka},{kd}] must be strictly positive & increasing: {curve:?}"
                );
                if ka < 0.25 {
                    let ref_sp = price_hawkes_cdo_tranche(&p, &make_spec(ka, kd), cfg_ref)
                        .unwrap()
                        .fair_tranche_spread;
                    let rel = (rep.fair_tranche_spread - ref_sp).abs() / ref_sp;
                    assert!(
                        rel < 1e-2,
                        "Severe shock Fixed(1) sh={sh} eta={eta} [{ka},{kd}] spread mismatch vs 16k ref: got={:.6e}, ref={ref_sp:.6e}, rel={rel:.3e}",
                        rep.fair_tranche_spread
                    );
                }
            }
        }
    }

    // 2. General shock laws (Gamma(2, 0.5), 5-atom & 24-atom DiscreteTable) at shape = 1e-4, delta_self = 0.
    let shock_cases: Vec<(&str, HawkesJumpDistribution<f64>, bool)> = vec![
        (
            "Gamma(2.0, 0.5)",
            HawkesJumpDistribution::Gamma {
                shape: 2.0,
                scale: 0.5,
            },
            true,
        ),
        (
            "5-atom DiscreteTable",
            HawkesJumpDistribution::DiscreteTable {
                losses: vec![0.2, 0.5, 1.0, 1.5, 1.8],
                probabilities: vec![0.2; 5],
            },
            false,
        ),
        (
            "24-atom DiscreteTable",
            HawkesJumpDistribution::DiscreteTable {
                losses: (0..24).map(|j| 0.1 + 1.8 * j as f64 / 23.0).collect(),
                probabilities: vec![1.0 / 24.0; 24],
            },
            false,
        ),
    ];
    for (label, shock_dist, strict_senior_mono) in &shock_cases {
        let p = HawkesContagionParams {
            initial_intensity: 1.0,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(1.0),
            self_excitation: 0.0,
            loss_distribution: HawkesJumpDistribution::Gamma {
                shape: 1e-4,
                scale: 0.01,
            },
            ext_arrival_rate: 0.001,
            ext_excitation: 5_000.0,
            ext_shock_distribution: shock_dist.clone(),
        };
        for &(ka, kd) in &[(0.15_f64, 0.30_f64), (0.30, 1.00)] {
            let rep = price_hawkes_cdo_tranche(&p, &make_spec(ka, kd), cfg).unwrap();
            let curve = &rep.expected_portfolio_tranche_loss_curve;
            if ka < 0.25 || *strict_senior_mono {
                assert!(
                    rep.fair_tranche_spread > 0.0
                        && rep.protection_leg_pv > 0.0
                        && curve.iter().all(|&x| x > 0.0)
                        && curve.windows(2).all(|w| w[1] > w[0]),
                    "Severe shock {label} [{ka},{kd}]: spread={:.6e}, curve={curve:?}",
                    rep.fair_tranche_spread
                );
            } else {
                // Bounded-support shocks at shape=1e-4 on [0.30, 1.00] have exact EL ~ 1e-20 (below COS floor ~1e-13).
                assert!(
                    rep.fair_tranche_spread > 0.0 && curve.iter().all(|&x| x > 0.0 && x < 1e-12),
                    "Severe shock {label} [{ka},{kd}]: spread={:.6e}, curve={curve:?}",
                    rep.fair_tranche_spread
                );
            }
        }
    }

    // 3. Combined Gamma(2.0, 0.5) shock + active self-excitation (eta = 0.85, shape = 1e-3).
    let p_comb = HawkesContagionParams {
        initial_intensity: 1.0,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(1.0),
        self_excitation: 0.85 / (1e-3 * 0.01),
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: 1e-3,
            scale: 0.01,
        },
        ext_arrival_rate: 0.001,
        ext_excitation: 5_000.0,
        ext_shock_distribution: HawkesJumpDistribution::Gamma {
            shape: 2.0,
            scale: 0.5,
        },
    };
    for &(ka, kd) in &[(0.15_f64, 0.30_f64), (0.30, 1.00)] {
        let rep = price_hawkes_cdo_tranche(&p_comb, &make_spec(ka, kd), cfg).unwrap();
        let curve = &rep.expected_portfolio_tranche_loss_curve;
        assert!(
            rep.fair_tranche_spread > 0.0
                && curve.iter().all(|&x| x > 0.0)
                && curve.windows(2).all(|w| w[1] > w[0]),
            "Combined Gamma shock + eta=0.85 [{ka},{kd}]: spread={:.6e}, curve={curve:?}",
            rep.fair_tranche_spread
        );
    }

    // 3. Dual AD w.r.t. Gamma shock shape & scale under severe macro shocks.
    let eval_gsh = |sy: f64, by: f64| -> f64 {
        let p = HawkesContagionParams {
            initial_intensity: 1.0,
            mean_reversion: 1.0,
            baseline: PiecewiseBaselineIntensity::constant(1.0),
            self_excitation: 0.0,
            loss_distribution: HawkesJumpDistribution::Gamma {
                shape: 1e-4,
                scale: 0.01,
            },
            ext_arrival_rate: 0.001,
            ext_excitation: 5_000.0,
            ext_shock_distribution: HawkesJumpDistribution::Gamma {
                shape: sy,
                scale: by,
            },
        };
        hawkes_expected_tranche_losses_batch(&p, 1.0, &[(0.0, 0.03)], cfg).unwrap()[0]
    };
    let p_gsh_d = HawkesContagionParams {
        initial_intensity: Dual::<2>::one(),
        mean_reversion: Dual::one(),
        baseline: PiecewiseBaselineIntensity::constant(Dual::one()),
        self_excitation: Dual::zero(),
        loss_distribution: HawkesJumpDistribution::Gamma {
            shape: Dual::from_value(1e-4),
            scale: Dual::from_value(0.01),
        },
        ext_arrival_rate: Dual::from_value(0.001),
        ext_excitation: Dual::from_value(5_000.0),
        ext_shock_distribution: HawkesJumpDistribution::Gamma {
            shape: Dual::variable(2.0, 0),
            scale: Dual::variable(0.5, 1),
        },
    };
    let el_gsh_d = hawkes_expected_tranche_losses_batch(
        &p_gsh_d,
        1.0,
        &[(Dual::zero(), Dual::from_value(0.03))],
        cfg,
    )
    .unwrap()[0];
    let fd_sy = (eval_gsh(2.0 + 1e-4, 0.5) - eval_gsh(2.0 - 1e-4, 0.5)) / 2e-4;
    let fd_by = (eval_gsh(2.0, 0.5 + 1e-4) - eval_gsh(2.0, 0.5 - 1e-4)) / 2e-4;
    for (idx, (ad, fd)) in [(el_gsh_d.d[0], fd_sy), (el_gsh_d.d[1], fd_by)]
        .into_iter()
        .enumerate()
    {
        let rel = (ad - fd).abs() / fd.abs().max(1e-12);
        assert!(
            rel < 1e-4,
            "Gamma shock Dual param {idx}: ad={ad:.8e}, fd={fd:.8e}, rel={rel:.3e}"
        );
    }
}

#[test]
fn hawkes_damping_bound_monotone_clamped_senior_el_and_baseline_validation() {
    // 1. Explicit damping_alpha exceeding alpha * max_strike <= 16.0 must return Err(InvalidInput)
    //    for both dollar-scaled tranches (alpha = 1.5, K = 100) and unit-notional tranches (alpha = 30, 50).
    let p_dollar = HawkesContagionParams {
        initial_intensity: 0.5,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity::constant(0.8),
        self_excitation: 0.30,
        loss_distribution: HawkesJumpDistribution::Exponential { mean: 0.6 },
        ext_arrival_rate: 0.2,
        ext_excitation: 2.0,
        ext_shock_distribution: HawkesJumpDistribution::Exponential { mean: 1.0 },
    };
    let tranches_dollar = [
        (0.0, 3.0),
        (3.0, 7.0),
        (7.0, 15.0),
        (15.0, 30.0),
        (30.0, 100.0),
    ];
    let err_dollar = hawkes_expected_tranche_losses_batch(
        &p_dollar,
        5.0,
        &tranches_dollar,
        HawkesFourierConfig {
            damping_alpha: Some(1.5),
            ..HawkesFourierConfig::default()
        },
    );
    assert!(
        matches!(err_dollar, Err(HawkesContagionError::InvalidInput(_))),
        "expected InvalidInput for alpha=1.5, max_strike=100, got {err_dollar:?}"
    );
    let el_auto = hawkes_expected_tranche_losses_batch(
        &p_dollar,
        5.0,
        &tranches_dollar,
        HawkesFourierConfig::default(),
    )
    .unwrap();
    let el_safe_alpha = hawkes_expected_tranche_losses_batch(
        &p_dollar,
        5.0,
        &tranches_dollar,
        HawkesFourierConfig {
            damping_alpha: Some(0.05),
            ..HawkesFourierConfig::default()
        },
    )
    .unwrap();
    for (k, (&a, &b)) in el_auto.iter().zip(&el_safe_alpha).enumerate() {
        let rel = (a - b).abs() / a.abs().max(1e-6);
        assert!(
            rel < 1e-3,
            "dollar tranche {k}: auto={a:.6e} vs alpha=0.05={b:.6e}"
        );
    }
    let el_near_bound = hawkes_expected_tranche_losses_batch(
        &p_dollar,
        5.0,
        &tranches_dollar,
        HawkesFourierConfig {
            damping_alpha: Some(0.15),
            ..HawkesFourierConfig::default()
        },
    )
    .unwrap();
    for (k, (&a, &b)) in el_auto.iter().zip(&el_near_bound).enumerate() {
        assert!(
            b >= 0.0 && (a - b).abs() < 1e-4,
            "dollar tranche {k} at alpha*K=15: auto={a:.6e} vs alpha=0.15={b:.6e}"
        );
    }

    let p_unit = HawkesContagionParams::self_exciting_flat(
        0.2,
        1.0,
        0.3,
        8.0,
        HawkesJumpDistribution::DiscreteTable {
            losses: vec![0.02, 0.05],
            probabilities: vec![0.7, 0.3],
        },
    );
    let spec_unit = HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: 0.30,
        detachment: 1.00,
        tranche_notional: 1.0,
        running_spread: 0.0,
        upfront_fraction: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
        accrual_fractions: Vec::new(),
        discount: HawkesDiscountCurve::FlatRate(0.03),
    };
    for bad_alpha in [30.0, 50.0, 16.01] {
        let err = price_hawkes_cdo_tranche(
            &p_unit,
            &spec_unit,
            HawkesFourierConfig {
                damping_alpha: Some(bad_alpha),
                ..HawkesFourierConfig::default()
            },
        );
        assert!(
            matches!(err, Err(HawkesContagionError::InvalidInput(_))),
            "expected InvalidInput for unit-notional alpha={bad_alpha}, got {err:?}"
        );
    }
    let ok_bound = price_hawkes_cdo_tranche(
        &p_unit,
        &spec_unit,
        HawkesFourierConfig {
            damping_alpha: Some(16.0),
            ..HawkesFourierConfig::default()
        },
    )
    .unwrap();
    assert!(ok_bound.fair_tranche_spread.is_finite() && ok_bound.fair_tranche_spread >= 0.0);

    // 2. Deep-OTM senior [0.60, 1.00] tranche under default config has clamped non-negative
    //    monotone EL, protection_leg_pv >= 0, and fair_tranche_spread >= 0.
    let spec_deep_senior = HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: 0.60,
        detachment: 1.00,
        tranche_notional: 10_000_000.0,
        running_spread: 0.0,
        upfront_fraction: 0.0,
        payment_times: vec![0.5, 1.0, 1.5, 2.0],
        accrual_fractions: Vec::new(),
        discount: HawkesDiscountCurve::FlatRate(0.03),
    };
    let rep = price_hawkes_cdo_tranche(&p_unit, &spec_deep_senior, HawkesFourierConfig::default())
        .unwrap();
    let el_curve = &rep.expected_portfolio_tranche_loss_curve;
    let frac_curve = &rep.expected_tranche_loss_fraction_curve;
    assert!(el_curve.iter().all(|&x| (0.0..=0.40).contains(&x)));
    assert!(el_curve.windows(2).all(|w| w[1] >= w[0]));
    assert!(frac_curve.iter().all(|&x| (0.0..=1.0).contains(&x)));
    assert!(frac_curve.windows(2).all(|w| w[1] >= w[0]));
    assert!(
        rep.protection_leg_pv >= 0.0,
        "protection_leg_pv={}",
        rep.protection_leg_pv
    );
    assert!(
        rep.fair_tranche_spread >= 0.0,
        "fair_tranche_spread={}",
        rep.fair_tranche_spread
    );

    // Dual evaluation of the same deep-OTM senior tranche remains finite and non-negative.
    let p_unit_d = HawkesContagionParams::self_exciting_flat(
        Dual::<1>::variable(0.2, 0),
        Dual::from_value(1.0),
        Dual::from_value(0.3),
        Dual::from_value(8.0),
        HawkesJumpDistribution::DiscreteTable {
            losses: vec![Dual::from_value(0.02), Dual::from_value(0.05)],
            probabilities: vec![Dual::from_value(0.7), Dual::from_value(0.3)],
        },
    );
    let spec_deep_d = HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: Dual::<1>::from_value(0.60),
        detachment: Dual::from_value(1.00),
        tranche_notional: Dual::from_value(10_000_000.0),
        running_spread: Dual::zero(),
        upfront_fraction: Dual::zero(),
        payment_times: vec![0.5, 1.0, 1.5, 2.0],
        accrual_fractions: Vec::new(),
        discount: HawkesDiscountCurve::FlatRate(Dual::from_value(0.03)),
    };
    let rep_d =
        price_hawkes_cdo_tranche(&p_unit_d, &spec_deep_d, HawkesFourierConfig::default()).unwrap();
    assert!(rep_d.protection_leg_pv.all_lanes_finite() && rep_d.protection_leg_pv.val() >= 0.0);
    assert!(rep_d.fair_tranche_spread.all_lanes_finite() && rep_d.fair_tranche_spread.val() >= 0.0);

    // 3. PiecewiseBaselineIntensity with empty knot_times and levels.len() != 1 must return InvalidInput.
    let p_bad_multi = HawkesContagionParams {
        initial_intensity: 0.5,
        mean_reversion: 1.0,
        baseline: PiecewiseBaselineIntensity {
            knot_times: Vec::new(),
            levels: vec![0.5, 5.0],
        },
        self_excitation: 0.2,
        loss_distribution: HawkesJumpDistribution::Fixed { loss: 0.05 },
        ext_arrival_rate: 0.0,
        ext_excitation: 0.0,
        ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: 0.05 },
    };
    assert!(matches!(
        p_bad_multi.validate(),
        Err(HawkesContagionError::InvalidInput(_))
    ));
    assert!(matches!(
        hawkes_analytical_moments(&p_bad_multi, 2.0),
        Err(HawkesContagionError::InvalidInput(_))
    ));

    let p_bad_dual = HawkesContagionParams {
        initial_intensity: Dual::<2>::from_value(0.5),
        mean_reversion: Dual::from_value(1.0),
        baseline: PiecewiseBaselineIntensity {
            knot_times: Vec::new(),
            levels: vec![Dual::variable(0.5, 0), Dual::variable(5.0, 1)],
        },
        self_excitation: Dual::from_value(0.2),
        loss_distribution: HawkesJumpDistribution::Fixed {
            loss: Dual::from_value(0.05),
        },
        ext_arrival_rate: Dual::zero(),
        ext_excitation: Dual::zero(),
        ext_shock_distribution: HawkesJumpDistribution::Fixed {
            loss: Dual::from_value(0.05),
        },
    };
    assert!(matches!(
        hawkes_analytical_moments(&p_bad_dual, 2.0),
        Err(HawkesContagionError::InvalidInput(_))
    ));

    let mut p_bad_empty = p_bad_multi.clone();
    p_bad_empty.baseline = PiecewiseBaselineIntensity {
        knot_times: Vec::new(),
        levels: Vec::new(),
    };
    assert!(matches!(
        p_bad_empty.validate(),
        Err(HawkesContagionError::InvalidInput(_))
    ));
}

#[test]
fn active_zero_macro_shocks_keep_the_mixed_moment_transform_and_count_risks() {
    // At rho = delta = 0, the mixed loading is the time integral of
    // exp(-kappa * t). Its integral again drives the count PGF.
    let c = Dual2::<2>::from_value;
    let mut p = HawkesContagionParams::self_exciting_flat(
        c(0.1),
        c(1.),
        c(0.1),
        c(0.),
        HawkesJumpDistribution::Fixed { loss: c(0.2) },
    );
    p.ext_arrival_rate = Dual2::variable(0., 0);
    p.ext_excitation = Dual2::variable(0., 1);
    let moments = hawkes_analytical_moments(&p, 1.).unwrap();
    let z = HawkesComplex::from_real(c(0.));
    let phi = hawkes_joint_laplace_transform(
        &p,
        1.,
        z,
        HawkesComplex::from_real(c(-1.)),
        z,
        Default::default(),
    )
    .unwrap();
    let pmf = hawkes_default_count_pmf(&p, 1., 1, Default::default()).unwrap();
    let accum = (-1_f64).exp();
    for (got, expected) in [
        (moments.expected_intensity, 1. - accum),
        (moments.expected_default_count, accum),
        (phi.log_transform.re, (accum - 1.) * accum),
        (pmf[0], -(-0.1_f64).exp() * accum),
        (pmf[1], 0.9 * (-0.1_f64).exp() * accum),
    ] {
        assert_eq!(got.d1, [0., 0.]);
        assert!(
            (got.d2[0][1] - expected).abs() < 5e-12,
            "{got:?} expected {expected}"
        );
        assert_eq!(got.d2[0][1], got.d2[1][0]);
    }
}

#[test]
fn ogata_constant_paths_have_no_sampling_error() {
    let mut p = HawkesContagionParams::self_exciting_flat(
        0.1,
        1.,
        0.1,
        0.,
        HawkesJumpDistribution::Fixed { loss: 0.2 },
    );
    for (intensity, horizon) in [(0.1, 5.), (1e305, 0.)] {
        p.initial_intensity = intensity;
        let report = simulate_hawkes_contagion_mc(
            &p,
            &HawkesMcConfig {
                horizon,
                num_paths: 20_000,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(report.var_intensity, 0.);
        assert_eq!(report.se_intensity, 0.);
        assert!((report.mean_intensity / intensity - 1.).abs() < 1e-12);
        if horizon == 0. {
            assert!(report.conditional_intensity_given_default.is_nan());
            assert!(report.conditional_intensity_given_no_default.is_finite());
        }
    }
}

#[test]
fn riccati_controls_and_unrepresentable_cos_sizes_fail_without_panicking() {
    let p = HawkesContagionParams::self_exciting_flat(
        0.1,
        1.,
        0.1,
        0.,
        HawkesJumpDistribution::Fixed { loss: 0.2 },
    );
    let z = HawkesComplex::from_real(0.);
    for cfg in [
        HawkesRiccatiConfig {
            rtol: f64::NAN,
            ..Default::default()
        },
        HawkesRiccatiConfig {
            atol: -1.,
            ..Default::default()
        },
        HawkesRiccatiConfig {
            min_steps_per_panel: usize::MAX,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            hawkes_joint_laplace_transform(&p, 1., z, z, z, cfg),
            Err(HawkesContagionError::InvalidInput(_))
        ));
    }
    let cfg = HawkesFourierConfig {
        method: HawkesInversionMethod::DampedCos,
        cos_terms: usize::MAX,
        ..Default::default()
    };
    assert!(matches!(
        hawkes_expected_capped_portfolio_loss(&p, 1., cfg),
        Err(HawkesContagionError::InvalidInput(_))
    ));
}

#[test]
fn cva_resolves_curve_pillars_and_preserves_normalized_exposure_units() {
    let mut p = HawkesContagionParams::self_exciting_flat(
        0.1,
        1.,
        0.1,
        0.,
        HawkesJumpDistribution::Fixed { loss: 0.2 },
    );
    let mut spec = HawkesContagionWwrCvaSpec {
        idiosyncratic_hazard: 0.1,
        cpty_contagion_beta: 0.,
        exposure_intensity_coupling: 0.,
        exposure_loss_coupling: 0.,
        recovery_rate: 0.4,
        exposure_times: vec![5.],
        exposure_profile: vec![1.],
        epe_at_zero: 1.,
        discount: HawkesDiscountCurve::DiscountFactors {
            times: vec![2.5, 5.],
            discount_factors: vec![0.95, 0.70],
        },
        quadrature_order: 8,
    };
    let price = |p: &HawkesContagionParams, s: &HawkesContagionWwrCvaSpec| {
        price_hawkes_contagion_wwr_cva(p, s, Default::default()).unwrap()
    };
    let leg = |d0: f64, d1: f64| {
        let r = 0.1 - (d1 / d0).ln() / 2.5;
        -d0 * (-r * 2.5).exp_m1() / r
    };
    let exact = 0.06 * (leg(1., 0.95) + (-0.25_f64).exp() * leg(0.95, 0.7));
    let report = price(&p, &spec);
    assert!((report.wwr_cva - exact).abs() < 1e-14);

    spec.discount = HawkesDiscountCurve::FlatRate(0.);
    spec.exposure_times[0] = 1.;
    spec.idiosyncratic_hazard = 1e-18;
    assert_eq!(price(&p, &spec).terminal_cpty_default_prob, 1e-18);

    // lambda is constant, so any finite log exposure tilt must cancel.
    spec.idiosyncratic_hazard = 0.01;
    spec.cpty_contagion_beta = 0.2;
    spec.exposure_intensity_coupling = -10_000.;
    let fixed = price(&p, &spec);
    assert!((fixed.wwr_cva + 0.6 * (-0.03_f64).exp_m1()).abs() < 2e-13);

    p.self_excitation = 2.;
    spec.exposure_intensity_coupling = 0.2;
    spec.exposure_loss_coupling = 1.;
    let base = price(&p, &spec);
    spec.epe_at_zero = 1e-20;
    spec.exposure_profile[0] = 1e-20;
    let small = price(&p, &spec);
    assert!(base.wwr_multiplier > 1.03);
    assert!((base.wwr_multiplier - small.wwr_multiplier).abs() < 1e-14);
}

#[test]
fn distinct_positive_horizons_retain_the_poisson_and_cva_limits() {
    let p = HawkesContagionParams::self_exciting_flat(
        1e14,
        1.,
        1e14,
        0.,
        HawkesJumpDistribution::Fixed { loss: 0.2 },
    );
    let t = 1e-14;
    let thin = thin_hawkes_to_constituents(
        &p,
        &HawkesConstituentThinningSpec {
            constituent_weights: vec![1., 1.],
            horizon: t,
            recovery_rate: 0.4,
            payment_times: vec![],
            discount: HawkesDiscountCurve::FlatRate(0.),
        },
        Default::default(),
    )
    .unwrap();
    assert!((thin.constituent_survival_probs[0] - (-0.5_f64).exp()).abs() < 1e-14);
    let spec = HawkesContagionWwrCvaSpec {
        idiosyncratic_hazard: 1e14,
        cpty_contagion_beta: 0.,
        exposure_intensity_coupling: 0.,
        exposure_loss_coupling: 0.,
        recovery_rate: 0.4,
        exposure_times: vec![t],
        exposure_profile: vec![1.],
        epe_at_zero: 1.,
        discount: HawkesDiscountCurve::FlatRate(0.),
        quadrature_order: 8,
    };
    let report = price_hawkes_contagion_wwr_cva(&p, &spec, Default::default()).unwrap();
    assert!((report.wwr_cva + 0.6 * (-1_f64).exp_m1()).abs() < 1e-14);
}

#[test]
fn rare_poisson_and_short_horizons_keep_rank_and_thinning_premiums() {
    let relative = |v: f64, w: f64| assert!((v / w - 1.).abs() < 3e-12, "{v:e} vs {w:e}");
    for (lambda, t) in [(1e-20, 1.), (1., 1e-16), (1e-8, 1.)] {
        let p = HawkesContagionParams::self_exciting_flat(
            lambda,
            1.,
            lambda,
            0.,
            HawkesJumpDistribution::Fixed { loss: 0.1 },
        );
        let discount = HawkesDiscountCurve::FlatRate(0.);
        let mu = lambda * t;
        let pmf = hawkes_default_count_pmf(&p, t, 3, Default::default()).unwrap();
        let mut term = (-mu).exp();
        for (i, q) in pmf.iter().enumerate() {
            if i != 0 {
                term *= mu / i as f64;
            }
            relative(*q, term);
        }
        let first = -(-mu).exp_m1();
        let second = (-mu).exp() * mu * mu * 0.5 * (1. + mu / 3.);
        for (k, prob) in [(1, first), (2, second)] {
            let v = price_hawkes_kth_to_default(
                &p,
                &HawkesKthToDefaultSpec {
                    side: ProtectionSide::Buyer,
                    default_order_k: k,
                    notional: 1e20,
                    recovery_rate: 0.,
                    running_spread: 0.,
                    payment_times: vec![t],
                    accrual_fractions: vec![t],
                    discount: discount.clone(),
                },
                Default::default(),
            )
            .unwrap();
            relative(v.protection_leg_pv, 1e20 * prob);
            relative(v.fair_spread, prob / ((1. - 0.5 * prob) * t));
        }
        let equity = price_hawkes_cdo_tranche(
            &p,
            &HawkesCdoTrancheSpec {
                side: ProtectionSide::Buyer,
                attachment: 0.,
                detachment: 0.05,
                tranche_notional: 1e20,
                running_spread: 0.,
                upfront_fraction: 0.,
                payment_times: vec![t],
                accrual_fractions: vec![t],
                discount: discount.clone(),
            },
            Default::default(),
        )
        .unwrap();
        relative(equity.protection_leg_pv, 1e20 * first);
        let thinning = thin_hawkes_to_constituents(
            &p,
            &HawkesConstituentThinningSpec {
                constituent_weights: vec![1e-20, 1.],
                horizon: t,
                payment_times: vec![t],
                recovery_rate: 0.,
                discount,
            },
            Default::default(),
        )
        .unwrap();
        relative(thinning.constituent_fair_spreads[0], lambda * 1e-20);
        relative(
            thinning.constituent_fair_spreads[1],
            first / ((1. - 0.5 * first) * t),
        );
        assert_eq!(thinning.pairwise_default_correlation[0][1], 0.);
    }
}

#[test]
fn tiny_constituent_price_agrees_with_the_hawkes_mean_count() {
    type J = Dual2<1>;
    let c = J::from_value;
    let tiny = 1e-20;
    for law in [
        HawkesJumpDistribution::Fixed { loss: c(0.1) },
        HawkesJumpDistribution::DiscreteTable {
            losses: vec![c(0.05), c(0.15)],
            probabilities: vec![c(0.5); 2],
        },
        HawkesJumpDistribution::Exponential { mean: c(0.1) },
        HawkesJumpDistribution::Gamma {
            shape: c(2.),
            scale: c(0.05),
        },
    ] {
        let p = HawkesContagionParams::self_exciting_flat(
            c(0.5),
            c(1.),
            c(0.5),
            J::variable(2., 0),
            law,
        );
        let q = thin_hawkes_to_constituents(
            &p,
            &HawkesConstituentThinningSpec {
                constituent_weights: vec![c(tiny), c(1.)],
                horizon: 1.,
                payment_times: vec![1.],
                recovery_rate: c(0.),
                discount: HawkesDiscountCurve::FlatRate(c(0.)),
            },
            Default::default(),
        )
        .unwrap()
        .constituent_fair_spreads[0];
        // P(first hit) / z tends to E[N]. At this weight the next term
        // is smaller than roundoff. Differentiate the mean-count ODE.
        let k = c(1.) - p.self_excitation * 0.1;
        let m = c(0.5) / k;
        let mean = m + (c(0.5) - m) * (-(-k).exp_m1()) / k;
        let obtained = q / tiny;
        for (x, y) in [
            (obtained.val, mean.val),
            (obtained.d1[0], mean.d1[0]),
            (obtained.d2[0][0], mean.d2[0][0]),
        ] {
            assert!((x - y).abs() < 2e-11, "{x:e} {y:e}");
        }
    }
}

#[test]
fn narrow_thinning_correlation_matches_the_one_event_limit_and_derivatives() {
    type J = Dual2<1>;
    let c = J::from_value;
    let lambda = J::variable(0.5, 0);
    let params = HawkesContagionParams::self_exciting_flat(
        lambda,
        c(1.),
        lambda,
        c(2.),
        HawkesJumpDistribution::Fixed { loss: c(0.1) },
    );
    let tiny = 1e-20_f64;
    let spec = HawkesConstituentThinningSpec {
        constituent_weights: vec![c(tiny), c(1.)],
        horizon: 1.,
        payment_times: vec![],
        recovery_rate: c(0.),
        discount: HawkesDiscountCurve::FlatRate(c(0.)),
    };
    let report = thin_hawkes_to_constituents(&params, &spec, Default::default()).unwrap();
    // G(u) = E[u^N]. Joint survival is G(0), the two marginals are
    // G(1-z) and G(z). Integrate the conditional one-event survival.
    let p0 = (-lambda).exp();
    let mean = lambda * (1.25 - 0.25 * (-(-0.8_f64).exp_m1()) / 0.8);
    let gl = ql_math::quadrature::gauss_legendre(16);
    let p1_over_p0 = lambda
        * gl.nodes()
            .iter()
            .zip(gl.weights())
            .map(|(&x, &w)| {
                let t = (x + 1.) * 0.5;
                (0.2 * (-t).exp_m1()).exp() * w * 0.5
            })
            .sum::<f64>();
    let target = (mean - p1_over_p0) * (p0 / (mean * (c(1.) - p0))).sqrt();
    let obtained = report.pairwise_default_correlation[0][1] / tiny.sqrt();
    for (x, y) in [
        (obtained.val, target.val),
        (obtained.d1[0], target.d1[0]),
        (obtained.d2[0][0], target.d2[0][0]),
    ] {
        assert!((x - y).abs() < 2e-11, "{x:e} {y:e}");
    }
}

#[test]
fn short_baseline_pulses_retain_the_no_default_atom_and_its_risk() {
    // At intensity zero, a baseline of 1/w on [0,w] contributes
    // integral 1 - exp(-1) expm1(w)/w before any self-excitation.
    let c = Dual2::<1>::from_value;
    let amp = Dual2::<1>::variable(1., 0);
    for width in [1e-2_f64, 1e-9, 1e-15, 1e-18] {
        let mu = amp * (1. - (-1_f64).exp() * width.exp_m1() / width);
        let no_default = (-mu).exp();
        for alpha in [0., 1.] {
            let model = HawkesContagionParams {
                baseline: PiecewiseBaselineIntensity::piecewise(
                    vec![width, 1.],
                    vec![amp / width, c(0.)],
                ),
                ..HawkesContagionParams::self_exciting_flat(
                    c(0.),
                    c(1.),
                    c(0.),
                    c(alpha),
                    HawkesJumpDistribution::Fixed { loss: c(0.1) },
                )
            };
            let atom = hawkes_default_count_pmf(&model, 1., 10, Default::default()).unwrap()[0];
            let el = hawkes_expected_tranche_losses_batch(
                &model,
                1.,
                &[(c(0.), c(0.1))],
                Default::default(),
            )
            .unwrap()[0];
            for v in [atom - no_default, el - (c(1.) - no_default) * 0.1] {
                assert!(
                    v.val.abs() < 2e-11 && v.d1[0].abs() < 2e-11 && v.d2[0][0].abs() < 2e-11,
                    "w={width:e} alpha={alpha} error={v:?}"
                );
            }
            if alpha == 0. {
                let thin = thin_hawkes_to_constituents(
                    &model,
                    &HawkesConstituentThinningSpec {
                        constituent_weights: vec![c(1.), c(1.)],
                        horizon: 1.,
                        payment_times: vec![],
                        recovery_rate: c(0.4),
                        discount: HawkesDiscountCurve::FlatRate(c(0.)),
                    },
                    Default::default(),
                )
                .unwrap();
                let error = thin.constituent_survival_probs[0] - (-mu * 0.5).exp();
                assert!(
                    error.val.abs() < 2e-11
                        && error.d1[0].abs() < 2e-11
                        && error.d2[0][0].abs() < 2e-11
                );
            }
        }
    }
}

#[test]
fn changing_time_units_preserves_all_hawkes_moments_and_loading_risks() {
    let c = Dual2::<1>::from_value;
    let normalized = |scale: f64| {
        let model = HawkesContagionParams {
            initial_intensity: c(1.2 * scale),
            mean_reversion: c(0.7 * scale),
            self_excitation: Dual2::<1>::variable(0.4, 0) * scale,
            baseline: PiecewiseBaselineIntensity::piecewise(
                vec![0.5 / scale, 3. / scale],
                vec![c(1.8 * scale), c(0.3 * scale)],
            ),
            loss_distribution: HawkesJumpDistribution::Exponential { mean: c(0.25) },
            ext_arrival_rate: c(0.5 * scale),
            ext_excitation: c(0.6 * scale),
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: c(0.75) },
        };
        let m = hawkes_analytical_moments(&model, 3. / scale).unwrap();
        [
            m.expected_intensity / scale,
            m.expected_default_count,
            m.expected_cumulative_loss,
            m.variance_intensity / scale / scale,
            m.variance_default_count,
            m.variance_cumulative_loss,
            m.cov_count_intensity / scale,
            m.cov_loss_intensity / scale,
        ]
    };
    let unit = normalized(1.);
    for scale in [1e-120, 1e120] {
        for (x, y) in normalized(scale).into_iter().zip(unit) {
            for (lhs, rhs) in [(x.val, y.val), (x.d1[0], y.d1[0]), (x.d2[0][0], y.d2[0][0])] {
                assert!(
                    (lhs / rhs - 1.).abs() < 1e-12,
                    "{scale:e} {lhs:e} vs {rhs:e}"
                );
            }
        }
    }
}

#[test]
fn ogata_resolves_slow_drift_and_short_late_panels() {
    let mut model = HawkesContagionParams::self_exciting_flat(
        0.,
        1e-18,
        1.,
        0.,
        HawkesJumpDistribution::Fixed { loss: 0.1 },
    );
    let config = HawkesMcConfig {
        horizon: 1.,
        num_paths: 32,
        ..Default::default()
    };
    let mc = simulate_hawkes_contagion_mc(&model, &config).unwrap();
    assert_eq!(mc.se_intensity, 0.);
    assert!((mc.mean_intensity / 1e-18 - 1.).abs() < 1e-15);

    let horizon = 1. + 1e-15;
    let rate = 1e16;
    model.mean_reversion = rate;
    model.baseline = PiecewiseBaselineIntensity::piecewise(vec![1., horizon], vec![0., rate]);
    let mc = simulate_hawkes_contagion_mc(
        &model,
        &HawkesMcConfig {
            horizon,
            num_paths: 10000,
            ..config
        },
    )
    .unwrap();
    let x = rate * (horizon - 1.);
    let mean = x + (-x).exp_m1();
    assert!(
        (mc.mean_default_count - mean).abs() < 5. * mc.se_default_count,
        "{mc:?}, expected {mean}"
    );
    assert_eq!(mc.se_intensity, 0.);
}

#[test]
fn pulse_perturbation_preserves_the_one_default_law_on_multiple_dates() {
    // In the zero-width pulse limit the first-event intensity is exp(-s).
    // For exactly one default, differentiate its subsequent survival factor
    // exp(-alpha * 0.1 * (1-exp(s-t))) at zero self-excitation.
    let c = Dual2::<1>::from_value;
    let model = HawkesContagionParams {
        baseline: PiecewiseBaselineIntensity::piecewise(vec![1e-18, 1.], vec![c(1e18), c(0.)]),
        ..HawkesContagionParams::self_exciting_flat(
            c(0.),
            c(1.),
            c(0.),
            Dual2::variable(0., 0),
            HawkesJumpDistribution::Fixed { loss: c(0.1) },
        )
    };
    let spec = HawkesCdoTrancheSpec {
        side: ProtectionSide::Buyer,
        attachment: c(0.),
        detachment: c(0.15),
        tranche_notional: c(1.),
        running_spread: c(0.),
        upfront_fraction: c(0.),
        payment_times: quarterly_schedule(1),
        accrual_fractions: vec![],
        discount: HawkesDiscountCurve::FlatRate(c(0.)),
    };
    let cfg = HawkesFourierConfig {
        method: HawkesInversionMethod::DampedCos,
        cos_terms: 2048,
        ..Default::default()
    };
    let curve = price_hawkes_cdo_tranche(&model, &spec, cfg)
        .unwrap()
        .expected_portfolio_tranche_loss_curve;
    for (t, el) in spec.payment_times.into_iter().zip(curve) {
        let e = (-t).exp();
        let mu = 1. - e;
        let p0 = (-mu).exp();
        let d1 = p0 * (mu - t * e) * 0.005;
        let d2 = -p0 * (1. - 2. * t * e - e * e) * 0.0005;
        assert!((el.val - (0.15 * (1. - p0) - 0.05 * p0 * mu)).abs() < 2e-11);
        assert!(
            (el.d1[0] - d1).abs() < 2e-8 && (el.d2[0][0] - d2).abs() < 1e-9,
            "{t} {el:?} {d1} {d2}"
        );
    }
}

#[test]
fn deterministic_hawkes_flow_retains_discounted_intensity_and_slow_risk() {
    let c = Dual2::<1>::from_value;
    let mut model = HawkesContagionParams::self_exciting_flat(
        c(1.),
        c(1e-18),
        Dual2::variable(1., 0),
        c(0.),
        HawkesJumpDistribution::Fixed { loss: c(0.1) },
    );
    let report = hawkes_analytical_moments(&model, 1.).unwrap();
    assert_eq!(report.expected_intensity.d1[0], 1e-18);
    model.initial_intensity = c(1e300);
    model.baseline = PiecewiseBaselineIntensity::constant(c(0.));
    model.mean_reversion = Dual2::variable(800., 0);
    let end = hawkes_analytical_moments(&model, 1.)
        .unwrap()
        .expected_intensity;
    let expected = 1e300 * (-400_f64).exp() * (-400_f64).exp();
    for x in [end.val, -end.d1[0], end.d2[0][0]] {
        assert!((x / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn riccati_clock_preserves_count_thinning_and_cva_risk() {
    // All intensities scale with the unit of time. The coefficient B and
    // the tilt on terminal intensity have reciprocal units.
    let c = Dual2::<1>::from_value;
    let solve = |s: f64| {
        let t = s.recip();
        let p = HawkesContagionParams {
            initial_intensity: c(0.7 * s),
            mean_reversion: c(2. * s),
            self_excitation: Dual2::<1>::variable(0.8, 0) * s,
            baseline: PiecewiseBaselineIntensity::piecewise(
                vec![0.4 * t, t],
                vec![c(0.2 * s), c(0.5 * s)],
            ),
            loss_distribution: HawkesJumpDistribution::Fixed { loss: c(0.1) },
            ext_arrival_rate: c(0.3 * s),
            ext_excitation: c(0.5 * s),
            ext_shock_distribution: HawkesJumpDistribution::Fixed { loss: c(0.3) },
        };
        let r = hawkes_joint_laplace_transform(
            &p,
            t,
            HawkesComplex::from_real(c(-0.25)),
            HawkesComplex::from_real(c(-0.7)),
            HawkesComplex::from_real(c(-0.1 * t)),
            Default::default(),
        )
        .unwrap();
        let pmf = hawkes_default_count_pmf(&p, t, 3, Default::default()).unwrap();
        let discount = HawkesDiscountCurve::FlatRate(c(0.));
        let thin = thin_hawkes_to_constituents(
            &p,
            &HawkesConstituentThinningSpec {
                constituent_weights: vec![c(3.), c(7.)],
                horizon: t,
                payment_times: vec![0.5 * t, t],
                recovery_rate: c(0.4),
                discount: discount.clone(),
            },
            Default::default(),
        )
        .unwrap();
        let cva = price_hawkes_contagion_wwr_cva(
            &p,
            &HawkesContagionWwrCvaSpec {
                idiosyncratic_hazard: c(0.2 * s),
                cpty_contagion_beta: c(0.3),
                exposure_intensity_coupling: c(0.05 * t),
                exposure_loss_coupling: c(0.5),
                recovery_rate: c(0.4),
                exposure_times: vec![t],
                exposure_profile: vec![c(1.)],
                epe_at_zero: c(1.),
                discount,
                quadrature_order: 12,
            },
            Default::default(),
        )
        .unwrap();
        [
            r.a.re,
            r.b.re * s,
            r.transform.re,
            pmf[0],
            pmf[1],
            thin.constituent_survival_probs[0],
            cva.independent_cva,
            cva.wwr_cva,
        ]
    };
    let base = solve(1.);
    for s in [1e-120, 1e120] {
        for (i, (x, y)) in solve(s).into_iter().zip(base).enumerate() {
            for (lhs, rhs) in [(x.val, y.val), (x.d1[0], y.d1[0]), (x.d2[0][0], y.d2[0][0])] {
                assert!(
                    (lhs - rhs).abs() < 2e-10,
                    "scale {s:e} component {i} {lhs:e} vs {rhs:e}"
                );
            }
        }
    }
}

#[test]
fn rapid_excitation_keeps_the_cluster_size_one_probability() {
    // At fixed branching ratio eta, the probability of one default over
    // a year tends to exp(-1) exp(-eta). The endpoint error is O(1/kappa).
    let c = Dual2::<1>::from_value;
    let eta = Dual2::<1>::variable(0.25, 0);
    let k = 1e16;
    let model = HawkesContagionParams::self_exciting_flat(
        c(1.),
        c(k),
        c(1.),
        eta * (2. * k),
        HawkesJumpDistribution::Fixed { loss: c(0.5) },
    );
    let pmf = hawkes_default_count_pmf(&model, 1., 2, Default::default()).unwrap();
    let err = pmf[1] - (-eta - 1.).exp();
    assert!((pmf[0].val - (-1_f64).exp()).abs() < 1e-13);
    assert!(
        err.val.abs() < 1e-12 && err.d1[0].abs() < 1e-12 && err.d2[0][0].abs() < 1e-12,
        "{err:?}"
    );
}

#[test]
fn poisson_count_grid_keeps_the_zero_atom_and_integer_mode_risk() {
    let c = Dual2::<1>::from_value;
    for (n, mass) in [
        (701, 0.015_066_050_848_907_032),
        (1000, 0.012_614_611_348_721_499),
    ] {
        let mean = Dual2::variable(n as f64, 0);
        let p = HawkesContagionParams::self_exciting_flat(
            mean,
            c(1.),
            mean,
            c(0.),
            HawkesJumpDistribution::Fixed { loss: c(0.01) },
        );
        let row = hawkes_default_count_pmf(&p, 1., 1600, Default::default()).unwrap();
        assert_eq!(row.len(), 1601);
        assert!(row.iter().all(|v| v.val >= 0.));
        assert!((row.iter().map(|x| x.val).sum::<f64>() - 1.).abs() < 5e-14);
        let p0 = (-mean.val).exp();
        assert!((row[0].val - p0).abs() <= p0 * 1e-13);
        // 90-digit exp(-n) n^n/n! and the first two mass derivatives.
        assert!((row[n].val - mass).abs() < 5e-16);
        assert!(row[n].d1[0].abs() < 1e-17);
        assert!((row[n].d2[0][0] + mass / mean.val).abs() < 5e-17);
        let prefix = hawkes_default_count_pmf(&p, 1., 2, Default::default()).unwrap();
        assert_eq!(prefix.len(), 3);
        assert_eq!(prefix, row[..3]);
    }
}

#[test]
fn stochastic_count_grid_accounts_for_transform_error_at_large_means() {
    // At lambda0 = baseline the unexcited path is constant. The
    // conditional mean follows m' = baseline - (1 - jump) m.
    let p = HawkesContagionParams::self_exciting_flat(
        2000.,
        1.,
        2000.,
        0.4,
        HawkesJumpDistribution::Fixed { loss: 1. },
    );
    let mean = 2000. * (1. + 0.4 * (-0.6_f64).exp_m1() / 0.6) / 0.6;
    let row = hawkes_default_count_pmf(&p, 1., 4095, Default::default()).unwrap();
    assert!(row.iter().all(|q| *q >= 0.));
    assert!((row.iter().sum::<f64>() - 1.).abs() < 5e-14);
    let implied: f64 = row.iter().enumerate().map(|(i, x)| i as f64 * x).sum();
    assert!((implied / mean - 1.).abs() < 1e-11, "{implied} vs {mean}");
}

#[test]
fn subcritical_count_law_resolves_the_tail_before_returning_a_prefix() {
    let p = HawkesContagionParams::self_exciting_flat(
        0.005,
        1.,
        0.,
        0.9,
        HawkesJumpDistribution::Fixed { loss: 1. },
    );
    let t = 20_f64;
    let p0 = (0.005 * (-t).exp_m1()).exp();
    let mean = -0.005 * (-0.1 * t).exp_m1() / 0.1;
    let prefix = hawkes_default_count_pmf(&p, t, 3, Default::default()).unwrap();
    assert_eq!(prefix.len(), 4);
    assert!((prefix[0] - p0).abs() < 1e-12);
    assert!(prefix.iter().sum::<f64>() < 1.);
    let spec = HawkesKthToDefaultSpec {
        side: ProtectionSide::Buyer,
        default_order_k: 1,
        notional: 1.,
        recovery_rate: 0.,
        running_spread: 0.,
        payment_times: vec![t],
        accrual_fractions: vec![],
        discount: HawkesDiscountCurve::FlatRate(0.),
    };
    for min_fft_size in [256, 1500] {
        let cfg = HawkesFourierConfig {
            min_fft_size,
            ..Default::default()
        };
        let report = price_hawkes_kth_to_default(&p, &spec, cfg).unwrap();
        let row = report.terminal_default_count_pmf;
        assert!(row.len() >= min_fft_size);
        assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
        let implied: f64 = row.iter().enumerate().map(|(i, x)| i as f64 * x).sum();
        assert!((implied - mean).abs() < 1e-9, "{implied} vs {mean}");
        assert!((report.protection_leg_pv - (1. - p0)).abs() < 1e-12);
        for (&q, &x) in prefix.iter().zip(&row) {
            assert!((q - x).abs() < 1e-12);
        }
    }
}

#[test]
fn stochastic_count_roundoff_cannot_create_negative_protection() {
    let p = HawkesContagionParams::self_exciting_flat(
        1.05,
        1.4,
        0.05,
        0.5,
        HawkesJumpDistribution::Fixed { loss: 1. },
    );
    let spec = HawkesKthToDefaultSpec {
        side: ProtectionSide::Buyer,
        default_order_k: 64,
        notional: 1.,
        recovery_rate: 0.,
        running_spread: 0.,
        payment_times: vec![1.],
        accrual_fractions: vec![],
        discount: HawkesDiscountCurve::FlatRate(0.),
    };
    let report = price_hawkes_kth_to_default(&p, &spec, Default::default()).unwrap();
    let row = report.terminal_default_count_pmf;
    let p0 = (-0.05 + (-1.4_f64).exp_m1() / 1.4).exp();
    assert!((row[0] - p0).abs() < 1e-14);
    assert!(row.iter().all(|x| *x >= 0.));
    assert!((row.iter().sum::<f64>() - 1.).abs() < 2e-14);
    assert!((0. ..=1.).contains(&report.survival_curve[0]));
    assert!((0. ..1e-12).contains(&report.protection_leg_pv));
}

#[test]
fn count_grid_refinement_discards_rejected_tape_nodes() {
    let run = |min_fft_size| {
        let _guard = TapeScope::guard_with_capacity(65_536);
        let x = TapeScope::with_active(|t| t.input(0.005));
        let c = TapeVar::from_f64;
        let p = HawkesContagionParams::self_exciting_flat(
            x,
            c(1.),
            c(0.),
            c(0.9),
            HawkesJumpDistribution::Fixed { loss: c(1.) },
        );
        let cfg = HawkesFourierConfig {
            min_fft_size,
            ..Default::default()
        };
        TapeScope::set_mark();
        let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
        let before = state();
        let result = hawkes_default_count_pmf(&p, 20., 2, cfg);
        if min_fft_size > 65_536 {
            assert!(matches!(result, Err(HawkesContagionError::InvalidInput(_))));
            assert_eq!(state(), before);
        } else {
            let atom = result.unwrap()[0];
            let expected = (-20_f64).exp_m1() * atom.val;
            assert!((TapeScope::gradient_from(atom).gradient(x) - expected).abs() < 2e-13);
        }
        state()
    };
    assert_eq!(run(256), run(1024));
    run(65_537);
}

#[test]
fn first_hit_survives_count_grid_limit() {
    // Every positive count exhausts these layers. The first arrival is
    // governed by the unexcited path, even if later clusters are large.
    let p = HawkesContagionParams::self_exciting_flat(
        0.1,
        1.,
        0.05,
        0.8,
        HawkesJumpDistribution::Fixed { loss: 1. },
    );
    let cfg = HawkesFourierConfig {
        min_fft_size: 65_537,
        ..Default::default()
    };
    let t = 1_f64;
    let pay = -(-0.05 * t + 0.05 * (-t).exp_m1()).exp_m1();
    let losses = hawkes_expected_tranche_losses_batch(&p, t, &[(0., 1.), (0.1, 0.2)], cfg).unwrap();
    assert!((losses[0] - pay).abs() < 3e-15, "{losses:?} vs {pay}");
    assert!((losses[1] - 0.1 * pay).abs() < 3e-15);
    assert!(matches!(
        hawkes_default_count_pmf(&p, t, 3, cfg),
        Err(HawkesContagionError::InvalidInput(_))
    ));
}
