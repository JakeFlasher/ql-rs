use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_vol::{
    DiscreteMarginal, JointSpxVixBridgeSpec, JointSpxVixMarginals, JointSpxVixMotBoundsSpec,
    JointSpxVixMotError, JointSpxVixPayoff, JointSpxVixPrior, SpxSmileSpec, TwoRegimeSpxVixSpec,
    build_two_regime_spx_vix_marginals, certify_joint_spx_vix_mot_lp,
    discretize_parametric_spx_vix_marginals, solve_joint_spx_vix_mot_bounds,
    solve_joint_spx_vix_mot_bounds_with_payoff, solve_joint_spx_vix_schrodinger_bridge,
    solve_joint_spx_vix_schrodinger_bridge_with_payoff, validate_joint_spx_vix_marginals,
};

fn default_two_regime_spec() -> TwoRegimeSpxVixSpec {
    TwoRegimeSpxVixSpec {
        forward_t1: 100.0,
        t1: 0.25,
        tau: 30.0 / 365.0,
        carry_factor: 1.0,
        spx_t1_vol: 0.20,
        n_spx_t1: 5,
        vix_levels: vec![0.14, 0.22, 0.34],
        spot_vol_leverage: -1.1,
        n_spx_t2: 13,
        spx_t2_z_max: 4.5,
    }
}

fn compact_two_regime_spec() -> TwoRegimeSpxVixSpec {
    TwoRegimeSpxVixSpec {
        forward_t1: 100.0,
        t1: 0.25,
        tau: 30.0 / 365.0,
        carry_factor: 1.0,
        spx_t1_vol: 0.18,
        n_spx_t1: 4,
        vix_levels: vec![0.15, 0.23, 0.33],
        spot_vol_leverage: -0.9,
        n_spx_t2: 9,
        spx_t2_z_max: 4.2,
    }
}

fn lift_marginals<T: Real>(m: &JointSpxVixMarginals<f64>) -> JointSpxVixMarginals<T> {
    let c = T::from_f64;
    JointSpxVixMarginals {
        spx_t1: DiscreteMarginal {
            support: m.spx_t1.support.iter().copied().map(c).collect(),
            probabilities: m.spx_t1.probabilities.iter().copied().map(c).collect(),
        },
        vix_t1: DiscreteMarginal {
            support: m.vix_t1.support.iter().copied().map(c).collect(),
            probabilities: m.vix_t1.probabilities.iter().copied().map(c).collect(),
        },
        spx_t2: DiscreteMarginal {
            support: m.spx_t2.support.iter().copied().map(c).collect(),
            probabilities: m.spx_t2.probabilities.iter().copied().map(c).collect(),
        },
        tau: c(m.tau),
        carry_factor: c(m.carry_factor),
    }
}

fn marginal_call_price(marg: &DiscreteMarginal<f64>, strike: f64) -> f64 {
    marg.support
        .iter()
        .zip(&marg.probabilities)
        .map(|(&x, &p)| p * (x - strike).max(0.0))
        .sum()
}

fn assert_all_triples_dominated(
    marginals: &JointSpxVixMarginals<f64>,
    payoff: &impl Fn(f64, f64, f64) -> f64,
    cert: &ql_vol::JointSpxVixLpCertification,
    tol: f64,
) {
    let n1 = marginals.spx_t1.support.len();
    let nv = marginals.vix_t1.support.len();
    let n2 = marginals.spx_t2.support.len();
    for i in 0..n1 {
        let s1 = marginals.spx_t1.support[i];
        for j in 0..nv {
            let v = marginals.vix_t1.support[j];
            for k in 0..n2 {
                let s2 = marginals.spx_t2.support[k];
                let g = payoff(s1, v, s2);
                let lo = cert.lower_hedge.evaluate_triple(marginals, i, j, k);
                let hi = cert.upper_hedge.evaluate_triple(marginals, i, j, k);
                assert!(
                    lo <= g + tol,
                    "sub-replication violated at ({i},{j},{k}): hedge={lo} > g={g}"
                );
                assert!(
                    hi + tol >= g,
                    "super-replication violated at ({i},{j},{k}): hedge={hi} < g={g}"
                );
            }
        }
    }
}

#[test]
fn exact_three_slice_repricing_martingale_and_cboe_vix_dispersion() {
    for &carry in &[1.0_f64, ((0.05 - 0.015) * (30.0 / 365.0_f64)).exp()] {
        let mut spec_gen = default_two_regime_spec();
        spec_gen.carry_factor = carry;
        let (marginals, gen_coupling) = build_two_regime_spx_vix_marginals(&spec_gen)
            .expect("two-regime generator must succeed");

        for prior in [
            JointSpxVixPrior::Product,
            JointSpxVixPrior::LognormalTransition,
        ] {
            let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
                marginals: marginals.clone(),
                prior: prior.clone(),
                epsilon: 1.0,
                max_iterations: 200,
                tolerance: 1e-12,
            })
            .expect("Schrodinger bridge must converge");

            assert!(
                rep.max_spx_t1_marginal_error < 1e-11,
                "SPX(T1) marginal err: {}",
                rep.max_spx_t1_marginal_error
            );
            assert!(
                rep.max_vix_t1_marginal_error < 1e-11,
                "VIX(T1) marginal err: {}",
                rep.max_vix_t1_marginal_error
            );
            assert!(
                rep.max_spx_t2_marginal_error < 1e-11,
                "SPX(T2) marginal err: {}",
                rep.max_spx_t2_marginal_error
            );
            assert!(
                rep.max_spx_martingale_error < 1e-10,
                "SPX weighted martingale err: {}",
                rep.max_spx_martingale_error
            );
            assert!(
                rep.max_conditional_spx_martingale_error < 1e-10,
                "SPX conditional martingale err: {}",
                rep.max_conditional_spx_martingale_error
            );
            assert!(
                rep.max_vix_dispersion_error < 1e-10,
                "VIX weighted dispersion err: {}",
                rep.max_vix_dispersion_error
            );
            assert!(
                rep.max_conditional_vix_dispersion_error < 1e-10,
                "VIX conditional dispersion err: {}",
                rep.max_conditional_vix_dispersion_error
            );

            // Verify zero unpinned gauge nullspace on the pinned reduced KKT Hessian.
            assert!(
                rep.reduced_hessian_min_singular_value > 0.0
                    && rep.reduced_hessian_min_singular_value
                        / rep.reduced_hessian_max_singular_value
                        > 1e-10,
                "reduced Hessian near-singular: min_sv={}, max_sv={}",
                rep.reduced_hessian_min_singular_value,
                rep.reduced_hessian_max_singular_value
            );

            // Exact simultaneous 3-slice call repricing across strikes (< 1e-10).
            for &k1 in &[80.0, 90.0, 95.0, 100.0, 105.0, 115.0] {
                let mkt = marginal_call_price(&marginals.spx_t1, k1);
                let mod_c = rep.spx_t1_call_price(&marginals, k1);
                assert!(
                    (mod_c - mkt).abs() < 1e-10,
                    "SPX(T1) call({k1}) mismatch: model={mod_c}, mkt={mkt}"
                );
            }
            for &kv in &[0.10, 0.16, 0.20, 0.25, 0.30] {
                let mkt = marginal_call_price(&marginals.vix_t1, kv);
                let mod_c = rep.vix_t1_call_price(&marginals, kv);
                assert!(
                    (mod_c - mkt).abs() < 1e-10,
                    "VIX(T1) call({kv}) mismatch: model={mod_c}, mkt={mkt}"
                );
            }
            for &k2 in &[75.0, 85.0, 95.0, 100.0, 105.0, 115.0, 125.0] {
                let mkt = marginal_call_price(&marginals.spx_t2, k2);
                let mod_c = rep.spx_t2_call_price(&marginals, k2);
                assert!(
                    (mod_c - mkt).abs() < 1e-10,
                    "SPX(T2) call({k2}) mismatch: model={mod_c}, mkt={mkt}"
                );
            }

            // Explicit per-cell conditional SPX martingale & conditional CBOE VIX log-contract check.
            for i in 0..rep.n_spx_t1 {
                let fi = marginals.forward_spx_t1(i);
                for j in 0..rep.n_vix_t1 {
                    let v2 = marginals.vix_t1.support[j].powi(2);
                    if let Some(cond_s) = rep.conditional_spx_mean(&marginals, i, j) {
                        assert!(
                            (cond_s - fi).abs() < 1e-10,
                            "cell ({i},{j}) E[S2|S1,V]={cond_s} != F1={fi}"
                        );
                    }
                    if let Some(cond_v2) = rep.conditional_vix_log_contract_var(&marginals, i, j) {
                        assert!(
                            (cond_v2 - v2).abs() < 1e-10,
                            "cell ({i},{j}) E[LC|S1,V]={cond_v2} != V^2={v2}"
                        );
                    }
                }
            }

            // Primal-dual strong duality identity: objective == E[g] + eps * KL, and KL >= 0.
            assert!(rep.kl_divergence >= -1e-12);
            assert!(
                (rep.objective_value - (rep.payoff_expectation + rep.kl_divergence)).abs() < 1e-11,
                "primal-dual mismatch: obj={}, kl={}",
                rep.objective_value,
                rep.kl_divergence
            );
        }

        // Exact prior-recovery oracle: when prior == feasible generator coupling, pi* == pi_0 and KL == 0.
        let rep_oracle = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: marginals.clone(),
            prior: JointSpxVixPrior::Custom(gen_coupling.clone()),
            epsilon: 1.0,
            max_iterations: 200,
            tolerance: 1e-12,
        })
        .expect("oracle prior bridge must converge");
        assert!(
            rep_oracle.kl_divergence.abs() < 1e-11,
            "oracle KL should be 0, got {}",
            rep_oracle.kl_divergence
        );
        let max_diff = rep_oracle
            .coupling
            .iter()
            .zip(&gen_coupling)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "oracle bridge did not recover generator coupling: max_diff={max_diff}"
        );
    }
}

#[test]
fn parametric_black_and_essvi_smile_discretization_and_calibration() {
    let t1 = 0.25;
    let tau = 30.0 / 365.0;
    let t2 = t1 + tau;

    // 1. Flat-vol Black smiles.
    let m_flat = discretize_parametric_spx_vix_marginals(
        100.0,
        1.0,
        tau,
        SpxSmileSpec::FlatVol {
            expiry: t1,
            vol: 0.20,
        },
        SpxSmileSpec::FlatVol {
            expiry: t2,
            vol: 0.21,
        },
        0.55,
        5,
        4,
        13,
        3.2,
    )
    .expect("flat-vol discretization must succeed");
    let rep_flat = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_flat.clone(),
        prior: JointSpxVixPrior::LognormalTransition,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("flat-vol Schrodinger bridge must converge");
    assert!(rep_flat.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_flat.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_flat.max_spx_t2_marginal_error < 1e-11);
    assert!(rep_flat.max_conditional_spx_martingale_error < 1e-10);
    assert!(rep_flat.max_conditional_vix_dispersion_error < 1e-10);

    // 2. Negatively skewed eSSVI smiles with non-unit carry factor.
    let carry = ((0.04 - 0.01) * tau).exp();
    let m_essvi = discretize_parametric_spx_vix_marginals(
        100.0,
        carry,
        tau,
        SpxSmileSpec::Essvi {
            expiry: t1,
            theta: 0.0100,
            rho: -0.50,
            psi: 0.14,
        },
        SpxSmileSpec::Essvi {
            expiry: t2,
            theta: 0.0145,
            rho: -0.50,
            psi: 0.17,
        },
        0.60,
        5,
        4,
        15,
        3.2,
    )
    .expect("eSSVI discretization must succeed");
    let rep_essvi = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_essvi.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 250,
        tolerance: 1e-12,
    })
    .expect("eSSVI Schrodinger bridge must converge");
    assert!(rep_essvi.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_essvi.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_essvi.max_spx_t2_marginal_error < 1e-11);
    assert!(rep_essvi.max_conditional_spx_martingale_error < 1e-10);
    assert!(rep_essvi.max_conditional_vix_dispersion_error < 1e-10);
    assert!(rep_essvi.reduced_hessian_min_singular_value > 0.0);
    // Negative SPX skew naturally induces negative spot-vol correlation under dispersion-constrained MOT.
    let corr = rep_essvi.spx_vix_correlation(&m_essvi);
    assert!(
        corr.is_finite() && corr < 0.0,
        "expected negative SPX-VIX correlation from negative eSSVI skew, got {corr}"
    );
}

#[test]
fn exact_lp_strong_duality_pointwise_hedges_and_eps_convergence() {
    let (marginals, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();

    // Pure Schrodinger bridge reference measure.
    let sb = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: marginals.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .unwrap();

    let builtin_payoffs = vec![
        JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: 1.0 },
        JointSpxVixPayoff::MidCurveVixSpxSpread {
            vix_weight: 1.0,
            spx_weight: -1.0,
            strike: 0.20,
        },
        JointSpxVixPayoff::ConditionalVarianceCall {
            spx_threshold: Some(100.0),
            var_strike: 0.03,
        },
        JointSpxVixPayoff::ConditionalVarianceCall {
            spx_threshold: None,
            var_strike: 0.04,
        },
        JointSpxVixPayoff::VixLeveragedSpxPayoff {
            rel_strike: 1.0,
            is_call: false,
        },
        JointSpxVixPayoff::VixLeveragedSpxPayoff {
            rel_strike: 1.0,
            is_call: true,
        },
    ];

    for payoff in &builtin_payoffs {
        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: marginals.clone(),
                prior: JointSpxVixPrior::Product,
                epsilon: 0.005,
                max_iterations: 250,
                tolerance: 1e-11,
                certify_lp: true,
            },
            payoff,
        )
        .unwrap_or_else(|e| panic!("bounds failed for {payoff:?}: {e:?}"));

        let lp = rep
            .lp_certification
            .as_ref()
            .expect("LP certification requested");
        assert!(
            lp.lower_duality_gap < 1e-9,
            "lower gap: {}",
            lp.lower_duality_gap
        );
        assert!(
            lp.upper_duality_gap < 1e-9,
            "upper gap: {}",
            lp.upper_duality_gap
        );
        assert!(lp.max_marginal_error < 1e-10);
        assert!(lp.max_spx_martingale_error < 1e-10);
        assert!(lp.max_vix_dispersion_error < 1e-10);
        assert!(
            lp.max_sub_replication_violation < 1e-9,
            "sub-rep violation: {}",
            lp.max_sub_replication_violation
        );
        assert!(
            lp.max_super_replication_violation < 1e-9,
            "super-rep violation: {}",
            lp.max_super_replication_violation
        );

        // Independent full-grid pointwise sub-/super-replication audit.
        let tau = marginals.tau;
        let carry = marginals.carry_factor;
        let eval_fn = |s1: f64, v: f64, s2: f64| match *payoff {
            JointSpxVixPayoff::ForwardStartSpxCall { rel_strike } => {
                (s2 / s1 - rel_strike).max(0.0)
            }
            JointSpxVixPayoff::MidCurveVixSpxSpread {
                vix_weight,
                spx_weight,
                strike,
            } => (vix_weight * v + spx_weight * (s2 / s1 - 1.0) - strike).max(0.0),
            JointSpxVixPayoff::ConditionalVarianceCall {
                spx_threshold,
                var_strike,
            } => {
                if let Some(b) = spx_threshold
                    && s1 > b
                {
                    0.0
                } else {
                    let lr = (s2 / (s1 * carry)).ln();
                    (lr * lr / tau - var_strike).max(0.0)
                }
            }
            JointSpxVixPayoff::VixLeveragedSpxPayoff {
                rel_strike,
                is_call,
            } => {
                let opt = if is_call {
                    (s2 / s1 - rel_strike).max(0.0)
                } else {
                    (rel_strike - s2 / s1).max(0.0)
                };
                v * opt
            }
        };
        assert_all_triples_dominated(&marginals, &eval_fn, lp, 1e-9);

        // Verify StaticVanillaPortfolio reproduces nodal static potentials at every atom.
        for (port, marg, nodal) in [
            (
                &lp.lower_vanilla_portfolios.spx_t1,
                &marginals.spx_t1,
                &lp.lower_hedge.static_spx_t1,
            ),
            (
                &lp.lower_vanilla_portfolios.vix_t1,
                &marginals.vix_t1,
                &lp.lower_hedge.static_vix_t1,
            ),
            (
                &lp.lower_vanilla_portfolios.spx_t2,
                &marginals.spx_t2,
                &lp.lower_hedge.static_spx_t2,
            ),
            (
                &lp.upper_vanilla_portfolios.spx_t1,
                &marginals.spx_t1,
                &lp.upper_hedge.static_spx_t1,
            ),
            (
                &lp.upper_vanilla_portfolios.vix_t1,
                &marginals.vix_t1,
                &lp.upper_hedge.static_vix_t1,
            ),
            (
                &lp.upper_vanilla_portfolios.spx_t2,
                &marginals.spx_t2,
                &lp.upper_hedge.static_spx_t2,
            ),
        ] {
            for (&x, &u) in marg.support.iter().zip(nodal) {
                assert!(
                    (port.evaluate(x) - u).abs() < 1e-11 * (1.0 + u.abs()),
                    "vanilla portfolio mismatch at x={x}: {} vs {u}",
                    port.evaluate(x)
                );
            }
        }

        // Schrodinger bridge price strictly inside [lp_lower, lp_upper], and entropic expectations bracketed.
        let sb_price = sb.price_builtin_payoff(&marginals, payoff);
        assert!(
            lp.exact_lower_bound + 1e-6 < sb_price && sb_price + 1e-6 < lp.exact_upper_bound,
            "SB price {sb_price} not strictly inside LP [{}, {}] for {payoff:?}",
            lp.exact_lower_bound,
            lp.exact_upper_bound
        );
        assert!(lp.exact_lower_bound <= rep.lower_primal_expectation + 1e-9);
        assert!(rep.lower_primal_expectation <= sb_price + 1e-9);
        assert!(sb_price <= rep.upper_primal_expectation + 1e-9);
        assert!(rep.upper_primal_expectation <= lp.exact_upper_bound + 1e-9);
    }

    // Entropic eps -> 0 convergence to exact LP bounds for ForwardStartSpxCall and custom closure.
    let custom_payoff = |s1: f64, v: f64, s2: f64| ((s2 / s1 - 1.0).abs() * v).max(0.0);
    let lp_custom = certify_joint_spx_vix_mot_lp(&marginals, custom_payoff).unwrap();
    assert_all_triples_dominated(&marginals, &custom_payoff, &lp_custom, 1e-9);

    let eps_ladder = [0.05_f64, 0.01, 0.002, 0.0005];
    let mut prev_low = f64::INFINITY;
    let mut prev_up = f64::NEG_INFINITY;
    for &eps in &eps_ladder {
        let rep = solve_joint_spx_vix_mot_bounds_with_payoff(
            &JointSpxVixMotBoundsSpec {
                marginals: marginals.clone(),
                prior: JointSpxVixPrior::Product,
                epsilon: eps,
                max_iterations: 300,
                tolerance: 1e-11,
                certify_lp: false,
            },
            custom_payoff,
        )
        .unwrap();
        assert!(rep.lower_primal_expectation <= prev_low + 1e-9);
        assert!(rep.upper_primal_expectation >= prev_up - 1e-9);
        assert!(rep.lower_primal_expectation >= lp_custom.exact_lower_bound - 1e-9);
        assert!(rep.upper_primal_expectation <= lp_custom.exact_upper_bound + 1e-9);
        prev_low = rep.lower_primal_expectation;
        prev_up = rep.upper_primal_expectation;
    }
    assert!(
        (prev_low - lp_custom.exact_lower_bound).abs() < 2e-3,
        "eps->0 lower did not converge to LP: {prev_low} vs {}",
        lp_custom.exact_lower_bound
    );
    assert!(
        (prev_up - lp_custom.exact_upper_bound).abs() < 2e-3,
        "eps->0 upper did not converge to LP: {prev_up} vs {}",
        lp_custom.exact_upper_bound
    );

    // Replicable static + martingale + dispersion payoff collapses [lp_lower, lp_upper] to exact constant.
    let tau = marginals.tau;
    let carry = marginals.carry_factor;
    let replicable = |s1: f64, v: f64, s2: f64| {
        let f1 = s1 * carry;
        let ds = s2 - f1;
        let dv = -(2.0 / tau) * (s2 / f1).ln() - v * v;
        3.5 + 0.02 * s1 + 1.5 * v + 0.01 * s2 + (0.005 * s1 * v) * ds + (0.2 * v) * dv
    };
    let lp_rep = certify_joint_spx_vix_mot_lp(&marginals, replicable).unwrap();
    let sb_rep = sb.price_payoff(&marginals, replicable);
    assert!((lp_rep.exact_upper_bound - lp_rep.exact_lower_bound).abs() < 1e-9);
    assert!((sb_rep - lp_rep.exact_lower_bound).abs() < 1e-9);
}

#[test]
fn feasibility_rejections_and_tape_rollback() {
    let (base, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();

    // 1. Inconsistent E[V^2] vs CBOE log-contract variance -> VixLogContractMismatch.
    let mut bad_vix = base.clone();
    for v in &mut bad_vix.vix_t1.support {
        *v *= 1.10;
    }
    assert_eq!(
        validate_joint_spx_vix_marginals(&bad_vix).unwrap_err(),
        JointSpxVixMotError::VixLogContractMismatch
    );
    assert_eq!(
        solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: bad_vix,
            prior: JointSpxVixPrior::Product,
            epsilon: 1.0,
            max_iterations: 100,
            tolerance: 1e-11,
        })
        .unwrap_err(),
        JointSpxVixMotError::VixLogContractMismatch
    );

    // 2. SPX convex-order violation (same mean, narrower S2 than S1) -> ConvexOrderViolation.
    let bad_cx = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![80.0, 100.0, 120.0],
            probabilities: vec![0.25, 0.50, 0.25],
        },
        DiscreteMarginal {
            support: vec![0.10, 0.20],
            probabilities: vec![0.5, 0.5],
        },
        DiscreteMarginal {
            support: vec![90.0, 100.0, 110.0],
            probabilities: vec![0.25, 0.50, 0.25],
        },
        30.0 / 365.0,
    );
    assert_eq!(
        validate_joint_spx_vix_marginals(&bad_cx).unwrap_err(),
        JointSpxVixMotError::ConvexOrderViolation
    );

    // 3. Martingale mean violation -> MartingaleMeanViolation.
    let mut bad_mean = base.clone();
    for s2 in &mut bad_mean.spx_t2.support {
        *s2 += 1.0;
    }
    assert_eq!(
        validate_joint_spx_vix_marginals(&bad_mean).unwrap_err(),
        JointSpxVixMotError::MartingaleMeanViolation
    );

    // 4. Negative weights, unnormalized probabilities, non-positive SPX, negative VIX -> InvalidInput.
    let mut bad_neg_p = base.clone();
    bad_neg_p.spx_t1.probabilities[0] = -0.1;
    bad_neg_p.spx_t1.probabilities[1] += 0.1;
    assert!(matches!(
        validate_joint_spx_vix_marginals(&bad_neg_p).unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));

    let mut bad_sum = base.clone();
    bad_sum.vix_t1.probabilities[0] += 0.05;
    assert!(matches!(
        validate_joint_spx_vix_marginals(&bad_sum).unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));

    let mut bad_spx0 = base.clone();
    bad_spx0.spx_t1.support[0] = 0.0;
    assert!(matches!(
        validate_joint_spx_vix_marginals(&bad_spx0).unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));

    let mut bad_vix_neg = base.clone();
    bad_vix_neg.vix_t1.support[0] = -0.05;
    assert!(matches!(
        validate_joint_spx_vix_marginals(&bad_vix_neg).unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));

    // 5. Jointly infeasible marginals where SPX convex order & E[V^2] == V_lc^2 BOTH hold,
    //    but VIX tail exceeds every cell's maximum achievable dispersion -> InfeasibleJointMarginals.
    let tau = 0.25;
    let s1 = DiscreteMarginal {
        support: vec![95.0, 105.0],
        probabilities: vec![0.5, 0.5],
    };
    let s2 = DiscreteMarginal {
        support: vec![90.0, 100.0, 110.0],
        probabilities: vec![0.35, 0.30, 0.35],
    };
    let e_ln_s1: f64 = s1
        .support
        .iter()
        .zip(&s1.probabilities)
        .map(|(&x, &p)| p * x.ln())
        .sum();
    let e_ln_s2: f64 = s2
        .support
        .iter()
        .zip(&s2.probabilities)
        .map(|(&x, &p)| p * x.ln())
        .sum();
    let target_v2 = (2.0 / tau) * (e_ln_s1 - e_ln_s2);
    // Split V into 0.0 (mass 0.99) and huge sqrt(target_v2 / 0.01) (mass 0.01) > V_max(i) for all i!
    let huge_v = (target_v2 / 0.01).sqrt();
    let infeasible_joint = JointSpxVixMarginals::new(
        s1,
        DiscreteMarginal {
            support: vec![0.0, huge_v],
            probabilities: vec![0.99, 0.01],
        },
        s2,
        tau,
    );
    assert_eq!(
        validate_joint_spx_vix_marginals(&infeasible_joint).unwrap_err(),
        JointSpxVixMotError::InfeasibleJointMarginals
    );

    // 6. Non-finite AD derivative lane rejection -> NonFinite.
    let m_d = lift_marginals::<Dual<1>>(&base);
    let bad_eps = Dual::<1> {
        val: 0.1,
        d: [f64::NAN],
    };
    assert_eq!(
        solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m_d,
            prior: JointSpxVixPrior::Product,
            epsilon: bad_eps,
            max_iterations: 100,
            tolerance: 1e-11,
        })
        .unwrap_err(),
        JointSpxVixMotError::InvalidInput(
            "require finite epsilon > 0, tolerance > 0, and max_iterations > 0"
        )
    );
    let mut m_d_nan = lift_marginals::<Dual<1>>(&base);
    m_d_nan.vix_t1.support[0] = Dual {
        val: m_d_nan.vix_t1.support[0].val,
        d: [f64::INFINITY],
    };
    assert_eq!(
        validate_joint_spx_vix_marginals(&m_d_nan).unwrap_err(),
        JointSpxVixMotError::NonFinite
    );

    // 7. Reverse-mode TapeScope::rollback_on_err: zero leaked tape ops across all error paths.
    {
        let _guard = TapeScope::guard_with_capacity(65_536);
        let mut m_tv = lift_marginals::<TapeVar>(&base);
        let v_eps = TapeScope::with_active(|t| t.input(0.05));
        let v_k = TapeScope::with_active(|t| t.input(1.0));
        m_tv.tau = TapeScope::with_active(|t| t.input(base.tau));

        let before = TapeScope::with_active(|t| t.ops.len());

        // Mid-computation NaN inside payoff closure after doing tape arithmetic.
        let err_bridge = solve_joint_spx_vix_schrodinger_bridge_with_payoff(
            &JointSpxVixBridgeSpec {
                marginals: m_tv.clone(),
                prior: JointSpxVixPrior::LognormalTransition,
                epsilon: v_eps,
                max_iterations: 100,
                tolerance: 1e-11,
            },
            |s1, v, s2| (s2 / s1 + v) * TapeVar::from_f64(f64::NAN),
        );
        assert_eq!(err_bridge.unwrap_err(), JointSpxVixMotError::NonFinite);
        assert_eq!(
            TapeScope::with_active(|t| t.ops.len()),
            before,
            "schrodinger_bridge_with_payoff leaked tape ops on error"
        );

        // Bounds error via negative strike.
        let err_bounds = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m_tv.clone(),
                prior: JointSpxVixPrior::Product,
                epsilon: v_eps,
                max_iterations: 100,
                tolerance: 1e-11,
                certify_lp: false,
            },
            &JointSpxVixPayoff::ForwardStartSpxCall {
                rel_strike: TapeVar::from_f64(-0.5),
            },
        );
        assert!(matches!(
            err_bounds.unwrap_err(),
            JointSpxVixMotError::InvalidInput(_)
        ));
        assert_eq!(
            TapeScope::with_active(|t| t.ops.len()),
            before,
            "mot_bounds leaked tape ops on invalid payoff"
        );

        // Bounds error via mid-computation NaN in custom closure.
        let err_bounds_nan = solve_joint_spx_vix_mot_bounds_with_payoff(
            &JointSpxVixMotBoundsSpec {
                marginals: m_tv.clone(),
                prior: JointSpxVixPrior::Product,
                epsilon: v_eps,
                max_iterations: 100,
                tolerance: 1e-11,
                certify_lp: true,
            },
            |s1, v, s2| (s2 - s1 * v) * v_k * TapeVar::from_f64(f64::NAN),
        );
        assert_eq!(err_bounds_nan.unwrap_err(), JointSpxVixMotError::NonFinite);
        assert_eq!(
            TapeScope::with_active(|t| t.ops.len()),
            before,
            "mot_bounds_with_payoff leaked tape ops on NaN payoff"
        );

        // Validation error on inconsistent VIX marginals.
        let mut m_tv_bad = m_tv.clone();
        m_tv_bad.vix_t1.support[0] = m_tv_bad.vix_t1.support[0] * 1.5;
        let before_val = TapeScope::with_active(|t| t.ops.len());
        assert_eq!(
            validate_joint_spx_vix_marginals(&m_tv_bad).unwrap_err(),
            JointSpxVixMotError::VixLogContractMismatch
        );
        assert_eq!(
            TapeScope::with_active(|t| t.ops.len()),
            before_val,
            "validate_joint_spx_vix_marginals leaked tape ops on error"
        );
    }
}

#[test]
fn penalty_risk_preserves_terminal_law_and_both_conditional_moments() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let (base, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();
    let spec = JointSpxVixBridgeSpec {
        marginals: lift_marginals(&base),
        prior: JointSpxVixPrior::LognormalTransition,
        epsilon: J::variable(Dual2::variable(1., 0)),
        max_iterations: 250,
        tolerance: 1e-12,
    };
    let report = solve_joint_spx_vix_schrodinger_bridge_with_payoff(&spec, |x, _, y| {
        (y - x).max_val(J::zero())
    })
    .unwrap();
    // Only the tilt changes. All three constraint families are fixed.
    let mut marginal = vec![0.; report.n_spx_t2];
    for i in 0..report.n_spx_t1 {
        let f = base.forward_spx_t1(i);
        for (j, &v) in base.vix_t1.support.iter().enumerate() {
            let (mut martingale, mut dispersion) = (0., 0.);
            for (k, &y) in base.spx_t2.support.iter().enumerate() {
                let dw = report.prob(i, j, k).dv.d2[0][0];
                marginal[k] += dw;
                martingale += dw * (y - f);
                dispersion += dw * (-2. * (y / f).ln() / base.tau - v * v);
            }
            assert!(martingale.abs() < 1e-8, "{i} {j} {martingale}");
            assert!(dispersion.abs() < 1e-8, "{i} {j} {dispersion}");
        }
    }
    assert!(marginal.iter().all(|x| x.abs() < 1e-8), "{marginal:?}");
}

#[test]
fn ad_svd_ift_parity_dual_dual2_tapevar_vs_central_fd() {
    let (base, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();

    // ------------------------------------------------------------------------
    // (A) Sensitivities wrt payoff strike K and regularization epsilon
    //     on solve_joint_spx_vix_mot_bounds (Dual, Dual2, TapeVar vs central FD).
    // ------------------------------------------------------------------------
    fn eval_bounds_k_eps<T: Real>(
        base_m: &JointSpxVixMarginals<f64>,
        strike: T,
        eps: T,
        certify_lp: bool,
    ) -> [T; 6] {
        let m = lift_marginals::<T>(base_m);
        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m,
                prior: JointSpxVixPrior::LognormalTransition,
                epsilon: eps,
                max_iterations: 250,
                tolerance: 1e-12,
                certify_lp,
            },
            &JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: strike },
        )
        .expect("bounds AD evaluation must succeed");
        [
            rep.entropic_lower_objective,
            rep.entropic_upper_objective,
            rep.lower_primal_expectation,
            rep.upper_primal_expectation,
            rep.lower_hedge.dynamic_spx_delta[1],
            rep.lower_hedge.dynamic_var_hedge[1],
        ]
    }

    let (k0, eps0) = (0.995, 0.03);
    let (hk1, hk2) = (1e-5, 1e-3);
    let (he1, he2) = (2e-6, 1e-4);

    let b0 = eval_bounds_k_eps(&base, k0, eps0, false);
    let uk1 = eval_bounds_k_eps(&base, k0 + hk1, eps0, false);
    let dk1 = eval_bounds_k_eps(&base, k0 - hk1, eps0, false);
    let uk2 = eval_bounds_k_eps(&base, k0 + hk2, eps0, false);
    let dk2 = eval_bounds_k_eps(&base, k0 - hk2, eps0, false);

    let ue1 = eval_bounds_k_eps(&base, k0, eps0 + he1, false);
    let de1 = eval_bounds_k_eps(&base, k0, eps0 - he1, false);
    let ue2 = eval_bounds_k_eps(&base, k0, eps0 + he2, false);
    let de2 = eval_bounds_k_eps(&base, k0, eps0 - he2, false);

    let d1_ep = eval_bounds_k_eps(
        &base,
        Dual::<2>::variable(k0, 0),
        Dual::<2>::variable(eps0 + 1e-6, 1),
        false,
    );
    let d1_em = eval_bounds_k_eps(
        &base,
        Dual::<2>::variable(k0, 0),
        Dual::<2>::variable(eps0 - 1e-6, 1),
        false,
    );

    let d1 = eval_bounds_k_eps(
        &base,
        Dual::<2>::variable(k0, 0),
        Dual::<2>::variable(eps0, 1),
        false,
    );
    let d2 = eval_bounds_k_eps(
        &base,
        Dual2::<2>::variable(k0, 0),
        Dual2::<2>::variable(eps0, 1),
        false,
    );
    {
        let _guard = TapeScope::guard_with_capacity(262_144);
        let vk = TapeScope::with_active(|t| t.input(k0));
        let ve = TapeScope::with_active(|t| t.input(eps0));
        // Also enable certify_lp: true under TapeVar to verify zero interference with reverse gradients!
        let tv = eval_bounds_k_eps(&base, vk, ve, true);
        for idx in 0..6 {
            let fd_k = (uk1[idx] - dk1[idx]) / (2.0 * hk1);
            let fd_e = (ue1[idx] - de1[idx]) / (2.0 * he1);
            let fd_kk = (uk2[idx] - 2.0 * b0[idx] + dk2[idx]) / (hk2 * hk2);
            let fd_ee = (ue2[idx] - 2.0 * b0[idx] + de2[idx]) / (he2 * he2);

            assert!(
                (d1[idx].d[0] - fd_k).abs() < 1e-6 * (1.0 + fd_k.abs()),
                "bounds[{idx}] Dual d/dK: ad={}, fd={fd_k}",
                d1[idx].d[0]
            );
            assert!(
                (d1[idx].d[1] - fd_e).abs() < 1e-6 * (1.0 + fd_e.abs()),
                "bounds[{idx}] Dual d/deps: ad={}, fd={fd_e}",
                d1[idx].d[1]
            );
            assert!(
                (d2[idx].d1[0] - d1[idx].d[0]).abs() < 1e-11 * (1.0 + d1[idx].d[0].abs()),
                "bounds[{idx}] Dual2 d1_K mismatch"
            );
            assert!(
                (d2[idx].d2[0][0] - fd_kk).abs() < 5e-4 * (1.0 + fd_kk.abs()),
                "bounds[{idx}] Dual2 d2/dK2: ad={}, fd={fd_kk}",
                d2[idx].d2[0][0]
            );
            let fd_ee_d1 = (d1_ep[idx].d[1] - d1_em[idx].d[1]) / 2e-6;
            assert!(
                (d2[idx].d2[1][1] - fd_ee_d1).abs() < 1e-6 * (1.0 + fd_ee_d1.abs()),
                "bounds[{idx}] Dual2 d2/deps2: ad={}, fd_d1={fd_ee_d1}, fd_f64={fd_ee}",
                d2[idx].d2[1][1]
            );
            assert!(
                (d2[idx].d2[1][1] - fd_ee).abs() < 5e-4 * (1.0 + fd_ee.abs()),
                "bounds[{idx}] Dual2 d2/deps2 vs f64 FD: ad={}, fd={fd_ee}",
                d2[idx].d2[1][1]
            );
            let adj = TapeScope::gradient_from(tv[idx]);
            assert!(
                (adj.gradient(vk) - d1[idx].d[0]).abs() < 1e-9 * (1.0 + d1[idx].d[0].abs()),
                "bounds[{idx}] TapeVar d/dK: tv={}, dual={}",
                adj.gradient(vk),
                d1[idx].d[0]
            );
            assert!(
                (adj.gradient(ve) - d1[idx].d[1]).abs() < 1e-9 * (1.0 + d1[idx].d[1].abs()),
                "bounds[{idx}] TapeVar d/deps: tv={}, dual={}",
                adj.gradient(ve),
                d1[idx].d[1]
            );
        }
    }

    // ------------------------------------------------------------------------
    // (B) Sensitivities wrt feasible marginal weights (VIX weights q(eta) preserving
    //     sum(q)=1 and E[V^2]=const) AND wrt VIX levels v(eta) (preserving E[V^2]=const)
    //     on solve_joint_spx_vix_schrodinger_bridge across Product & LognormalTransition priors!
    // ------------------------------------------------------------------------
    let v0 = base.vix_t1.support[0];
    let v1 = base.vix_t1.support[1];
    let v2 = base.vix_t1.support[2];
    // Feasible 3-point VIX weight perturbation vector dq with sum(dq)=0 and sum(dq * v^2)=0:
    //   dq0 = (v2^2 - v1^2), dq1 = -(v2^2 - v0^2), dq2 = (v1^2 - v0^2) (normalized).
    let raw_dq = [v2 * v2 - v1 * v1, -(v2 * v2 - v0 * v0), v1 * v1 - v0 * v0];
    let norm_dq = raw_dq.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let dq = [
        raw_dq[0] / norm_dq,
        raw_dq[1] / norm_dq,
        raw_dq[2] / norm_dq,
    ];

    for prior_is_ln in [false, true] {
        let eval_marg_vix = |eta_q: f64, eta_v: f64| -> [f64; 5] {
            eval_marg_vix_t(&base, dq, prior_is_ln, eta_q, eta_v)
        };

        fn eval_marg_vix_t<T: Real>(
            base_m: &JointSpxVixMarginals<f64>,
            dq: [f64; 3],
            prior_is_ln: bool,
            eta_q: T,
            eta_v: T,
        ) -> [T; 5] {
            let mut m = lift_marginals::<T>(base_m);
            // 1) Perturb VIX weights along exact (sum q = 1, E[V^2] = const) direction.
            for (j, &c_dq) in dq.iter().enumerate() {
                m.vix_t1.probabilities[j] += eta_q * c_dq;
            }
            // 2) Perturb VIX levels (v_0, v_2) nonlinearly so q_0 v_0(eta_v)^2 + q_2 v_2(eta_v)^2 = const!
            let q0 = m.vix_t1.probabilities[0];
            let q2 = m.vix_t1.probabilities[2];
            let v0_base = m.vix_t1.support[0];
            let v2_base = m.vix_t1.support[2];
            let v0_new = v0_base + eta_v;
            let v2_sq_new = v2_base * v2_base + (q0 / q2) * (v0_base * v0_base - v0_new * v0_new);
            m.vix_t1.support[0] = v0_new;
            m.vix_t1.support[2] = v2_sq_new.sqrt();

            let prior = if prior_is_ln {
                JointSpxVixPrior::LognormalTransition
            } else {
                JointSpxVixPrior::Product
            };
            let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
                marginals: m.clone(),
                prior,
                epsilon: T::one(),
                max_iterations: 250,
                tolerance: 1e-12,
            })
            .expect("bridge AD evaluation must succeed");
            let fs_price = rep.price_builtin_payoff(
                &m,
                &JointSpxVixPayoff::ForwardStartSpxCall {
                    rel_strike: T::from_f64(1.0),
                },
            );
            let lev_price = rep.price_builtin_payoff(
                &m,
                &JointSpxVixPayoff::VixLeveragedSpxPayoff {
                    rel_strike: T::from_f64(1.0),
                    is_call: false,
                },
            );
            [
                rep.kl_divergence,
                rep.objective_value,
                fs_price,
                lev_price,
                rep.spx_vix_correlation(&m),
            ]
        }

        let (h1, h2) = (5e-6, 1e-4);
        let base_val = eval_marg_vix(0.0, 0.0);
        let uq1 = eval_marg_vix(h1, 0.0);
        let dq1 = eval_marg_vix(-h1, 0.0);
        let uq2 = eval_marg_vix(h2, 0.0);
        let dq2 = eval_marg_vix(-h2, 0.0);

        let uv1 = eval_marg_vix(0.0, h1);
        let dv1 = eval_marg_vix(0.0, -h1);
        let uv2 = eval_marg_vix(0.0, h2);
        let dv2 = eval_marg_vix(0.0, -h2);

        let d1 = eval_marg_vix_t(
            &base,
            dq,
            prior_is_ln,
            Dual::<2>::variable(0.0, 0),
            Dual::<2>::variable(0.0, 1),
        );
        let d1_vp = eval_marg_vix_t(
            &base,
            dq,
            prior_is_ln,
            Dual::<2>::variable(0.0, 0),
            Dual::<2>::variable(1e-6, 1),
        );
        let d1_vm = eval_marg_vix_t(
            &base,
            dq,
            prior_is_ln,
            Dual::<2>::variable(0.0, 0),
            Dual::<2>::variable(-1e-6, 1),
        );
        let d2 = eval_marg_vix_t(
            &base,
            dq,
            prior_is_ln,
            Dual2::<2>::variable(0.0, 0),
            Dual2::<2>::variable(0.0, 1),
        );

        let _guard = TapeScope::guard_with_capacity(262_144);
        let vq = TapeScope::with_active(|t| t.input(0.0));
        let vv = TapeScope::with_active(|t| t.input(0.0));
        let tv = eval_marg_vix_t(&base, dq, prior_is_ln, vq, vv);

        for idx in 0..5 {
            let fd_q = (uq1[idx] - dq1[idx]) / (2.0 * h1);
            let fd_v = (uv1[idx] - dv1[idx]) / (2.0 * h1);
            let fd_qq = (uq2[idx] - 2.0 * base_val[idx] + dq2[idx]) / (h2 * h2);
            let fd_vv = (uv2[idx] - 2.0 * base_val[idx] + dv2[idx]) / (h2 * h2);
            let fd_vv_d1 = (d1_vp[idx].d[1] - d1_vm[idx].d[1]) / 2e-6;
            let fd_qv_d1 = (d1_vp[idx].d[0] - d1_vm[idx].d[0]) / 2e-6;

            assert!(
                (d1[idx].d[0] - fd_q).abs() < 1e-6 * (1.0 + fd_q.abs()),
                "prior_ln={prior_is_ln} out[{idx}] Dual d/dq: ad={}, fd={fd_q}",
                d1[idx].d[0]
            );
            assert!(
                (d1[idx].d[1] - fd_v).abs() < 1e-6 * (1.0 + fd_v.abs()),
                "prior_ln={prior_is_ln} out[{idx}] Dual d/dv: ad={}, fd={fd_v}",
                d1[idx].d[1]
            );
            assert!(
                (d2[idx].d2[0][0] - fd_qq).abs() < 5e-4 * (1.0 + fd_qq.abs()),
                "prior_ln={prior_is_ln} out[{idx}] Dual2 d2/dq2: ad={}, fd={fd_qq}",
                d2[idx].d2[0][0]
            );
            assert!(
                (d2[idx].d2[1][1] - fd_vv_d1).abs() < 1e-6 * (1.0 + fd_vv_d1.abs()),
                "prior_ln={prior_is_ln} out[{idx}] Dual2 d2/dv2 vs Dual1 FD: ad={}, fd_d1={fd_vv_d1}",
                d2[idx].d2[1][1]
            );
            assert!(
                (d2[idx].d2[0][1] - fd_qv_d1).abs() < 1e-6 * (1.0 + fd_qv_d1.abs()),
                "prior_ln={prior_is_ln} out[{idx}] Dual2 d2/dqdv vs Dual1 FD: ad={}, fd_d1={fd_qv_d1}",
                d2[idx].d2[0][1]
            );
            assert!(
                (d2[idx].d2[1][1] - fd_vv).abs() < 5e-4 * (1.0 + fd_vv.abs()),
                "prior_ln={prior_is_ln} out[{idx}] Dual2 d2/dv2: ad={}, fd={fd_vv}",
                d2[idx].d2[1][1]
            );
            let adj = TapeScope::gradient_from(tv[idx]);
            assert!(
                (adj.gradient(vq) - d1[idx].d[0]).abs() < 1e-9 * (1.0 + d1[idx].d[0].abs()),
                "prior_ln={prior_is_ln} out[{idx}] TapeVar d/dq mismatch"
            );
            assert!(
                (adj.gradient(vv) - d1[idx].d[1]).abs() < 1e-9 * (1.0 + d1[idx].d[1].abs()),
                "prior_ln={prior_is_ln} out[{idx}] TapeVar d/dv mismatch"
            );
        }
    }

    // ------------------------------------------------------------------------
    // (C) Feasible 4-point SPX(T2) marginal-weight perturbation preserving
    //     sum(r)=1, E[S2]=const, AND E[ln S2]=const!
    // ------------------------------------------------------------------------
    let ks = [1usize, 3, 5, 7];
    let s: [f64; 4] = ks.map(|k| base.spx_t2.support[k]);
    // Solve [1, 1, 1; s0, s1, s2; ln s0, ln s1, ln s2] * [dr0, dr1, dr2]^T = -[1, s3, ln s3]^T.
    let mat = nalgebra::Matrix3::new(
        1.0,
        1.0,
        1.0,
        s[0],
        s[1],
        s[2],
        s[0].ln(),
        s[1].ln(),
        s[2].ln(),
    );
    let rhs = -nalgebra::Vector3::new(1.0, s[3], s[3].ln());
    let sol = mat.lu().solve(&rhs).unwrap();
    let dr_raw = [sol[0], sol[1], sol[2], 1.0];
    let dr_scale = dr_raw.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let dr: [f64; 4] = dr_raw.map(|x| x / dr_scale);

    fn eval_spx2_weights<T: Real>(
        base_m: &JointSpxVixMarginals<f64>,
        ks: [usize; 4],
        dr: [f64; 4],
        eta_r: T,
    ) -> [T; 2] {
        let mut m = lift_marginals::<T>(base_m);
        for (&k, &c_dr) in ks.iter().zip(&dr) {
            m.spx_t2.probabilities[k] += eta_r * c_dr;
        }
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: T::one(),
            max_iterations: 250,
            tolerance: 1e-12,
        })
        .expect("SPX(T2) weight perturbation bridge must succeed");
        [
            rep.kl_divergence,
            rep.price_builtin_payoff(
                &m,
                &JointSpxVixPayoff::MidCurveVixSpxSpread {
                    vix_weight: T::from_f64(1.0),
                    spx_weight: T::from_f64(-1.0),
                    strike: T::from_f64(0.18),
                },
            ),
        ]
    }
    let hr1 = 1e-5;
    let hr2 = 5e-4;
    let r0 = eval_spx2_weights(&base, ks, dr, 0.0);
    let ru1 = eval_spx2_weights(&base, ks, dr, hr1);
    let rd1 = eval_spx2_weights(&base, ks, dr, -hr1);
    let ru2 = eval_spx2_weights(&base, ks, dr, hr2);
    let rd2 = eval_spx2_weights(&base, ks, dr, -hr2);
    let rd2_ad = eval_spx2_weights(&base, ks, dr, Dual2::<1>::variable(0.0, 0));
    for idx in 0..2 {
        let fd1 = (ru1[idx] - rd1[idx]) / (2.0 * hr1);
        let fd2 = (ru2[idx] - 2.0 * r0[idx] + rd2[idx]) / (hr2 * hr2);
        assert!(
            (rd2_ad[idx].d1[0] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
            "SPX(T2) weight d1[{idx}]: ad={}, fd={fd1}",
            rd2_ad[idx].d1[0]
        );
        assert!(
            (rd2_ad[idx].d2[0][0] - fd2).abs() < 5e-4 * (1.0 + fd2.abs()),
            "SPX(T2) weight d2[{idx}]: ad={}, fd={fd2}",
            rd2_ad[idx].d2[0][0]
        );
    }
}

#[test]
fn edge_cases_infeasible_cells_zero_vix_face_and_degenerate_single_slice() {
    // 1. Mixed interior + strictly infeasible cells:
    //    Construct a feasible coupling where outer S1 atoms (85, 115) sit close to S2 boundaries (80, 120),
    //    so outer S1 atoms CANNOT support high VIX (v_hi = 0.70), while center S1 = 100 CAN!
    let tau = 0.25;
    let s1_sup = vec![85.0, 100.0, 115.0];
    let s2_sup = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    // For i=0 (f=85): V_max^2(85) using {80, 120}: beta = 35/40 = 0.875,
    //   q(80;85) = 8*( -5/85 - ln(80/85) ) = 0.0144, q(120;85) = 8*(35/85 - ln(120/85)) = 0.535 -> V_max^2 = 0.0795 (v_max ~ 0.282).
    // For i=1 (f=100): V_max^2(100) using {80, 120}: beta = 0.5,
    //   q(80;100) = 0.185, q(120;100) = 0.141 -> V_max^2 = 0.163 (v_max ~ 0.404).
    // Pick v_lo = 0.20 (v^2 = 0.04, interior for all i) and v_hi = 0.35 (v^2 = 0.1225, ONLY feasible for i=1!).
    let breg = |s2: f64, f: f64| (2.0 / tau) * ((s2 - f) / f - (s2 / f).ln());
    let solve_w = |fi: f64, v2: f64| -> Vec<f64> {
        // Explicit 3-atom exact conditional weights using {80, 100, 120} or {80, 90, 120} for construction.
        let mut lp = microlp::Problem::new(microlp::OptimizationDirection::Minimize);
        let vars: Vec<_> = (0..5).map(|_| lp.add_var(0.0, (0.0, 1.0))).collect();
        lp.add_constraint(
            vars.iter().map(|&v| (v, 1.0)),
            microlp::ComparisonOp::Eq,
            1.0,
        );
        lp.add_constraint(
            vars.iter().enumerate().map(|(k, &v)| (v, s2_sup[k] - fi)),
            microlp::ComparisonOp::Eq,
            0.0,
        );
        lp.add_constraint(
            vars.iter()
                .enumerate()
                .map(|(k, &v)| (v, breg(s2_sup[k], fi) - v2)),
            microlp::ComparisonOp::Eq,
            0.0,
        );
        let sol = lp.solve().unwrap().into_solution().unwrap();
        vars.iter().map(|&v| sol[v].max(0.0)).collect()
    };
    let w_0_lo = solve_w(85.0, 0.20_f64.powi(2));
    let w_1_lo = solve_w(100.0, 0.20_f64.powi(2));
    let w_1_hi = solve_w(100.0, 0.35_f64.powi(2));
    let w_2_lo = solve_w(115.0, 0.20_f64.powi(2));
    // Cell masses: (0,lo)=0.20, (1,lo)=0.25, (1,hi)=0.35, (2,lo)=0.20 (infeasible cells (0,hi) & (2,hi) get 0!).
    let mut r_mix = vec![0.0; 5];
    for k in 0..5 {
        r_mix[k] = 0.20 * w_0_lo[k] + 0.25 * w_1_lo[k] + 0.35 * w_1_hi[k] + 0.20 * w_2_lo[k];
    }
    let m_mixed = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: s1_sup,
            probabilities: vec![0.20, 0.60, 0.20],
        },
        DiscreteMarginal {
            support: vec![0.20, 0.35],
            probabilities: vec![0.65, 0.35],
        },
        DiscreteMarginal {
            support: s2_sup,
            probabilities: r_mix,
        },
        tau,
    );
    let summary = validate_joint_spx_vix_marginals(&m_mixed).expect("mixed grid must be feasible");
    assert_eq!(
        summary.infeasible_cells, 2,
        "expected (0,hi) and (2,hi) infeasible"
    );
    assert_eq!(summary.interior_cells, 4);

    let rep_mixed = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_mixed.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("mixed interior+infeasible bridge must converge");
    assert!(rep_mixed.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_mixed.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_mixed.max_spx_t2_marginal_error < 1e-11);
    assert!(rep_mixed.max_conditional_spx_martingale_error < 1e-10);
    assert!(rep_mixed.max_conditional_vix_dispersion_error < 1e-10);
    assert!(rep_mixed.reduced_hessian_min_singular_value > 0.0);
    // Infeasible cells (0, 1) and (2, 1) must have exact zero probability.
    for k in 0..5 {
        assert_eq!(rep_mixed.prob(0, 1, k), 0.0);
        assert_eq!(rep_mixed.prob(2, 1, k), 0.0);
    }

    // LP certification on mixed grid MUST dominate EVERY triple, INCLUDING the infeasible cells (0,1,k) and (2,1,k)!
    let payoff_mix = |s1: f64, v: f64, s2: f64| (s2 / s1 - 1.0 + v).max(0.0);
    let lp_mix = certify_joint_spx_vix_mot_lp(&m_mixed, payoff_mix).unwrap();
    assert!(lp_mix.lower_duality_gap < 1e-9);
    assert!(lp_mix.upper_duality_gap < 1e-9);
    assert!(lp_mix.max_sub_replication_violation < 1e-9);
    assert!(lp_mix.max_super_replication_violation < 1e-9);
    assert_all_triples_dominated(&m_mixed, &payoff_mix, &lp_mix, 1e-9);

    // 2. Zero-VIX boundary-face atom (v_0 = 0.0 paired with exact S2 atom -> CellKind::Face1) + Dual2 AD.
    let s1_z = vec![90.0, 100.0, 110.0];
    let s2_z = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    let w_90_pos = solve_w_on(&s2_z, 90.0, 0.25_f64.powi(2), tau);
    let w_100_pos = solve_w_on(&s2_z, 100.0, 0.25_f64.powi(2), tau);
    let w_110_pos = solve_w_on(&s2_z, 110.0, 0.25_f64.powi(2), tau);
    // Put 0.10 mass on (90, v=0)->90, 0.20 on (100, v=0)->100, 0.10 on (110, v=0)->110,
    // and remaining 0.60 mass on v=0.25 across i=0,1,2.
    let mut r_z = vec![0.0; 5];
    r_z[1] += 0.10;
    r_z[2] += 0.20;
    r_z[3] += 0.10;
    for k in 0..5 {
        r_z[k] += 0.15 * w_90_pos[k] + 0.30 * w_100_pos[k] + 0.15 * w_110_pos[k];
    }
    let m_zero_vix = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: s1_z,
            probabilities: vec![0.25, 0.50, 0.25],
        },
        DiscreteMarginal {
            support: vec![0.0, 0.25],
            probabilities: vec![0.40, 0.60],
        },
        DiscreteMarginal {
            support: s2_z,
            probabilities: r_z,
        },
        tau,
    );
    let sum_z = validate_joint_spx_vix_marginals(&m_zero_vix).unwrap();
    assert_eq!(sum_z.boundary_face_cells, 3);
    assert_eq!(sum_z.interior_cells, 3);

    let rep_z = solve_joint_spx_vix_mot_bounds(
        &JointSpxVixMotBoundsSpec {
            marginals: lift_marginals::<Dual2<1>>(&m_zero_vix),
            prior: JointSpxVixPrior::Product,
            epsilon: Dual2::from_f64(0.02),
            max_iterations: 200,
            tolerance: 1e-12,
            certify_lp: true,
        },
        &JointSpxVixPayoff::ForwardStartSpxCall {
            rel_strike: Dual2::variable(1.01, 0),
        },
    )
    .expect("zero-VIX boundary-face Dual2 MOT bounds must succeed");
    assert!(rep_z.entropic_lower_objective.all_lanes_finite());
    assert!(rep_z.entropic_upper_objective.all_lanes_finite());
    assert!(rep_z.max_marginal_error < 1e-11);
    assert!(rep_z.max_spx_martingale_error < 1e-10);
    assert!(rep_z.max_vix_dispersion_error < 1e-10);
    let lp_z = rep_z.lp_certification.unwrap();
    assert!(lp_z.lower_duality_gap < 1e-9);
    assert!(lp_z.upper_duality_gap < 1e-9);
    assert!(lp_z.max_sub_replication_violation < 1e-9);
    assert!(lp_z.max_super_replication_violation < 1e-9);

    // 3. Degenerate single-point S1 and V (N1 = 1, NV = 1, N2 = 5): unique coupling pi_{0,0,k} = r_k.
    let s2_deg = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    let r_deg = vec![0.10, 0.20, 0.40, 0.20, 0.10];
    let v2_deg: f64 = s2_deg
        .iter()
        .zip(&r_deg)
        .map(|(&s2, &r)| r * (-(2.0 / tau) * (s2 / 100.0).ln()))
        .sum();
    let m_deg = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![100.0],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: vec![v2_deg.sqrt()],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: s2_deg,
            probabilities: r_deg.clone(),
        },
        tau,
    );
    let rep_deg = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_deg,
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 100,
        tolerance: 1e-12,
    })
    .expect("N1=1, NV=1 bridge must converge");
    assert!(rep_deg.reduced_hessian_min_singular_value > 0.0);
    for (k, &rk) in r_deg.iter().enumerate() {
        assert!((rep_deg.prob(0, 0, k) - rk).abs() < 1e-12);
    }
}

fn solve_w_on(s2_sup: &[f64], fi: f64, v2: f64, tau: f64) -> Vec<f64> {
    let breg = |s2: f64| (2.0 / tau) * ((s2 - fi) / fi - (s2 / fi).ln());
    let mut lp = microlp::Problem::new(microlp::OptimizationDirection::Minimize);
    let vars: Vec<_> = (0..s2_sup.len())
        .map(|_| lp.add_var(0.0, (0.0, 1.0)))
        .collect();
    lp.add_constraint(
        vars.iter().map(|&v| (v, 1.0)),
        microlp::ComparisonOp::Eq,
        1.0,
    );
    lp.add_constraint(
        vars.iter().enumerate().map(|(k, &v)| (v, s2_sup[k] - fi)),
        microlp::ComparisonOp::Eq,
        0.0,
    );
    lp.add_constraint(
        vars.iter()
            .enumerate()
            .map(|(k, &v)| (v, breg(s2_sup[k]) - v2)),
        microlp::ComparisonOp::Eq,
        0.0,
    );
    let sol = lp.solve().unwrap().into_solution().unwrap();
    vars.iter().map(|&v| sol[v].max(0.0)).collect()
}

#[test]
fn adversarial_reducible_two_component_spx_vix_gauge_and_lp() {
    // Reducible 2-component SPX topology touching at interior contact K* = 100.0:
    //   Component 1: s1 = 90.0  -> s2 in {75, 85, 95, 100}
    //   Component 2: s1 = 110.0 -> s2 in {100, 105, 115, 125}
    // Two VIX levels {0.16, 0.26} connect to BOTH components (connected G_{1V} with 2 VIX levels),
    // testing exact shared-b single-middle-node gauge pinning (neither over-pinned nor under-pinned).
    let tau = 0.25;
    let s1_sup = vec![90.0, 110.0];
    let s2_sup = vec![75.0, 85.0, 95.0, 100.0, 105.0, 115.0, 125.0];
    let c1_s2 = &s2_sup[0..4]; // {75, 85, 95, 100}
    let c2_s2 = &s2_sup[3..7]; // {100, 105, 115, 125}
    let v_lo = 0.14_f64;
    let v_hi = 0.20_f64;

    let w_0_lo = solve_w_on(c1_s2, 90.0, v_lo * v_lo, tau);
    let w_0_hi = solve_w_on(c1_s2, 90.0, v_hi * v_hi, tau);
    let w_1_lo = solve_w_on(c2_s2, 110.0, v_lo * v_lo, tau);
    let w_1_hi = solve_w_on(c2_s2, 110.0, v_hi * v_hi, tau);

    // Cell masses: (0, lo)=0.20, (0, hi)=0.30, (1, lo)=0.35, (1, hi)=0.15
    let mut r = vec![0.0; 7];
    for idx in 0..4 {
        r[idx] += 0.20 * w_0_lo[idx] + 0.30 * w_0_hi[idx];
        r[3 + idx] += 0.35 * w_1_lo[idx] + 0.15 * w_1_hi[idx];
    }
    let marginals = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: s1_sup,
            probabilities: vec![0.50, 0.50],
        },
        DiscreteMarginal {
            support: vec![v_lo, v_hi],
            probabilities: vec![0.55, 0.45],
        },
        DiscreteMarginal {
            support: s2_sup,
            probabilities: r,
        },
        tau,
    );

    let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: marginals.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 250,
        tolerance: 1e-12,
    })
    .expect("reducible 2-component SPX-VIX Schrodinger bridge must converge");

    assert!(rep.max_spx_t1_marginal_error < 1e-11);
    assert!(rep.max_vix_t1_marginal_error < 1e-11);
    assert!(rep.max_spx_t2_marginal_error < 1e-11);
    assert!(rep.max_conditional_spx_martingale_error < 1e-10);
    assert!(rep.max_conditional_vix_dispersion_error < 1e-10);
    assert!(
        rep.reduced_hessian_min_singular_value > 0.0
            && rep.reduced_hessian_min_singular_value / rep.reduced_hessian_max_singular_value
                > 1e-10,
        "reducible reduced Hessian singular: min={}, max={}",
        rep.reduced_hessian_min_singular_value,
        rep.reduced_hessian_max_singular_value
    );
    // Contact-crossing triples (s1=90 -> s2>100, s1=110 -> s2<100) must carry exact zero mass.
    for j in 0..2 {
        for k in 4..7 {
            assert_eq!(rep.prob(0, j, k), 0.0);
        }
        for k in 0..3 {
            assert_eq!(rep.prob(1, j, k), 0.0);
        }
    }

    // LP certification must satisfy strong duality AND dominate contact-crossing triples!
    let payoff = |s1: f64, v: f64, s2: f64| ((s2 - s1).abs() / 100.0 + 0.5 * v).max(0.0);
    let lp = certify_joint_spx_vix_mot_lp(&marginals, payoff).unwrap();
    assert!(lp.lower_duality_gap < 1e-9);
    assert!(lp.upper_duality_gap < 1e-9);
    assert!(lp.max_sub_replication_violation < 1e-9);
    assert!(lp.max_super_replication_violation < 1e-9);
    assert_all_triples_dominated(&marginals, &payoff, &lp, 1e-9);

    // Dual2 AD parity wrt strike on reducible 2-component topology.
    let eval_red = |k: Dual2<1>| {
        solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: lift_marginals::<Dual2<1>>(&marginals),
                prior: JointSpxVixPrior::Product,
                epsilon: Dual2::from_f64(0.05),
                max_iterations: 200,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: k },
        )
        .unwrap()
        .entropic_lower_objective
    };
    let k0 = 1.01;
    let hk = 1e-4;
    let d2 = eval_red(Dual2::variable(k0, 0));
    let up = eval_red(Dual2::from_f64(k0 + hk)).val;
    let dn = eval_red(Dual2::from_f64(k0 - hk)).val;
    let fd1 = (up - dn) / (2.0 * hk);
    let fd2 = (up - 2.0 * d2.val + dn) / (hk * hk);
    assert!((d2.d1[0] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()));
    assert!((d2.d2[0][0] - fd2).abs() < 5e-4 * (1.0 + fd2.abs()));
}

#[test]
fn adversarial_face2_boundary_cells_and_zero_prob_padding() {
    // Construct a Face2 boundary cell where v_hi^2 == V_max^2(i) for i = 1 (s1 = 100 on {80, 90, 100, 110, 120})
    // AND include zero-probability padding atoms on all three slices!
    let tau = 0.25;
    let breg = |s2: f64, f: f64| (2.0 / tau) * ((s2 - f) / f - (s2 / f).ln());
    let s2_act = [80.0, 90.0, 100.0, 110.0, 120.0];
    // For f = 100 on {80, ..., 120}: upper face is {80, 120} with w = (0.5, 0.5).
    let v_max_sq_100 = 0.5 * breg(80.0, 100.0) + 0.5 * breg(120.0, 100.0);
    let v_hi = v_max_sq_100.sqrt();
    let v_lo = 0.20_f64;

    let w_90_lo = solve_w_on(&s2_act, 90.0, v_lo * v_lo, tau);
    let w_100_lo = solve_w_on(&s2_act, 100.0, v_lo * v_lo, tau);
    let w_110_lo = solve_w_on(&s2_act, 110.0, v_lo * v_lo, tau);
    // Cell masses: (90, lo)=0.25, (100, lo)=0.25, (100, hi)=0.25 [Face2 on {80, 120}], (110, lo)=0.25.
    let mut r_act = [0.0; 5];
    for k in 0..5 {
        r_act[k] = 0.25 * w_90_lo[k] + 0.25 * w_100_lo[k] + 0.25 * w_110_lo[k];
    }
    r_act[0] += 0.125;
    r_act[4] += 0.125;

    // Pad all three marginals with extra zero-probability atoms!
    let marginals = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![85.0, 90.0, 100.0, 110.0, 115.0],
            probabilities: vec![0.0, 0.25, 0.50, 0.25, 0.0],
        },
        DiscreteMarginal {
            support: vec![0.05, v_lo, v_hi, 0.90],
            probabilities: vec![0.0, 0.75, 0.25, 0.0],
        },
        DiscreteMarginal {
            support: vec![70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0],
            probabilities: vec![0.0, r_act[0], r_act[1], r_act[2], r_act[3], r_act[4], 0.0],
        },
        tau,
    );
    let summary = validate_joint_spx_vix_marginals(&marginals).unwrap();
    assert_eq!(
        summary.boundary_face_cells, 1,
        "expected 1 Face2 cell at (100, v_hi)"
    );
    assert_eq!(summary.interior_cells, 3);
    assert_eq!(summary.infeasible_cells, 2);

    let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: marginals.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("Face2 + zero-prob padding bridge must converge");
    assert!(rep.max_spx_t1_marginal_error < 1e-11);
    assert!(rep.max_vix_t1_marginal_error < 1e-11);
    assert!(rep.max_spx_t2_marginal_error < 1e-11);
    assert!(rep.max_conditional_spx_martingale_error < 1e-10);
    assert!(rep.max_conditional_vix_dispersion_error < 1e-10);
    assert!((rep.objective_value - (rep.payoff_expectation + rep.kl_divergence)).abs() < 1e-11);
    // Face2 cell (i=2, j=2) must concentrate 0.25 mass exclusively on {80 (k=1), 120 (k=5)} equally!
    assert!((rep.prob(2, 2, 1) - 0.125).abs() < 1e-11);
    assert!((rep.prob(2, 2, 5) - 0.125).abs() < 1e-11);
    assert_eq!(rep.prob(2, 2, 3), 0.0);

    let payoff = |s1: f64, v: f64, s2: f64| (s2 / s1 - 1.0).max(0.0) * v;
    let lp = certify_joint_spx_vix_mot_lp(&marginals, payoff).unwrap();
    assert!(lp.lower_duality_gap < 1e-9);
    assert!(lp.upper_duality_gap < 1e-9);
    assert!(lp.max_sub_replication_violation < 1e-9);
    assert!(lp.max_super_replication_violation < 1e-9);
    assert_all_triples_dominated(&marginals, &payoff, &lp, 1e-9);
}

#[test]
fn adversarial_lp_infeasible_after_necessary_prechecks_pass() {
    // Construct a triple where:
    // - SPX convex order holds strictly,
    // - E[V^2] == (2/tau) * (E[ln S1] - E[ln S2]) holds to machine precision,
    // - Every individual (i, j) cell is strictly interior (so necessary prechecks pass!),
    // YET VIX is too dispersed (50/50 split between very low and very high VIX) to be matched
    // by the specific SPX(T2) tail probabilities -> genuinely infeasible joint MOT!
    let tau = 0.25;
    let s1 = DiscreteMarginal {
        support: vec![95.0, 105.0],
        probabilities: vec![0.5, 0.5],
    };
    // Very tight S2 distribution concentrated around {90, 95, 100, 105, 110} with tiny outer tails
    // at {70, 130} (prob 1e-4 each): individual cells have large V_max^2(i) because 70 and 130 are active,
    // yet r(70) = r(130) = 1e-4 cannot supply the huge tail mass needed by a high VIX atom of mass 0.30!
    let s2_sup = vec![70.0, 90.0, 95.0, 100.0, 105.0, 110.0, 130.0];
    let r = vec![1e-4, 0.1499, 0.25, 0.20, 0.25, 0.1499, 1e-4];
    let e_ln_s1: f64 = s1
        .support
        .iter()
        .zip(&s1.probabilities)
        .map(|(&x, &p)| p * x.ln())
        .sum();
    let e_ln_s2: f64 = s2_sup.iter().zip(&r).map(|(&x, &p)| p * x.ln()).sum();
    let v2_target = (2.0 / tau) * (e_ln_s1 - e_ln_s2);
    // Split V into v_lo = 0.02 (mass 0.70) and v_hi = sqrt((v2_target - 0.70*0.02^2)/0.30) (mass 0.30).
    let v_lo = 0.02_f64;
    let v_hi = ((v2_target - 0.70 * v_lo * v_lo) / 0.30).sqrt();
    let m_infeas = JointSpxVixMarginals::new(
        s1,
        DiscreteMarginal {
            support: vec![v_lo, v_hi],
            probabilities: vec![0.70, 0.30],
        },
        DiscreteMarginal {
            support: s2_sup,
            probabilities: r,
        },
        tau,
    );
    // Confirm necessary cell-level prechecks pass (every cell is interior!).
    let sum = validate_joint_spx_vix_marginals(&m_infeas)
        .expect("necessary prechecks should pass before global LP infeasibility");
    assert_eq!(sum.interior_cells, 4);

    // Both LP certification AND Schrodinger bridge must detect InfeasibleJointMarginals cleanly!
    let lp_err = certify_joint_spx_vix_mot_lp(&m_infeas, |_, _, _| 1.0).unwrap_err();
    assert_eq!(lp_err, JointSpxVixMotError::InfeasibleJointMarginals);

    let sb_err = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_infeas,
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 150,
        tolerance: 1e-11,
    })
    .unwrap_err();
    assert_eq!(sb_err, JointSpxVixMotError::InfeasibleJointMarginals);
}

#[test]
fn adversarial_carry_factor_and_tau_ad_parity() {
    let mut spec = compact_two_regime_spec();
    spec.carry_factor = ((0.05 - 0.015) * spec.tau).exp();
    let (base, _) = build_two_regime_spx_vix_marginals(&spec).unwrap();

    // Scale carry_factor -> s2 scales proportionally (keeps ratio s2 / (s1*carry) invariant while
    // changing ForwardStartSpxCall = max(s2 / s1 - K, 0) smoothly!);
    // Scale tau -> v_j scales as sqrt(tau_0 / tau) (keeps tau * v_j^2 invariant so log-contract identity holds!).
    fn eval_carry_tau<T: Real>(base_m: &JointSpxVixMarginals<f64>, carry: T, tau: T) -> [T; 3] {
        let mut m = lift_marginals::<T>(base_m);
        let carry_ratio = carry / base_m.carry_factor;
        let tau_v_scale = (T::from_f64(base_m.tau) / tau).sqrt();
        m.carry_factor = carry;
        m.tau = tau;
        for s2 in &mut m.spx_t2.support {
            *s2 *= carry_ratio;
        }
        for v in &mut m.vix_t1.support {
            *v *= tau_v_scale;
        }
        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m.clone(),
                prior: JointSpxVixPrior::LognormalTransition,
                epsilon: T::from_f64(0.03),
                max_iterations: 200,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &JointSpxVixPayoff::VixLeveragedSpxPayoff {
                rel_strike: T::from_f64(1.0),
                is_call: true,
            },
        )
        .expect("carry/tau AD evaluation must succeed");
        [
            rep.entropic_lower_objective,
            rep.upper_primal_expectation,
            rep.lower_hedge.dynamic_var_hedge[1],
        ]
    }

    let c0 = base.carry_factor;
    let t0 = base.tau;
    let (hc, ht) = (1e-5, 1e-5);
    let d1 = eval_carry_tau(
        &base,
        Dual::<2>::variable(c0, 0),
        Dual::<2>::variable(t0, 1),
    );
    let d2 = eval_carry_tau(
        &base,
        Dual2::<2>::variable(c0, 0),
        Dual2::<2>::variable(t0, 1),
    );
    let d1_cp = eval_carry_tau(
        &base,
        Dual::<2>::variable(c0 + 1e-6, 0),
        Dual::<2>::variable(t0, 1),
    );
    let d1_cm = eval_carry_tau(
        &base,
        Dual::<2>::variable(c0 - 1e-6, 0),
        Dual::<2>::variable(t0, 1),
    );
    let d1_tp = eval_carry_tau(
        &base,
        Dual::<2>::variable(c0, 0),
        Dual::<2>::variable(t0 + 1e-6, 1),
    );
    let d1_tm = eval_carry_tau(
        &base,
        Dual::<2>::variable(c0, 0),
        Dual::<2>::variable(t0 - 1e-6, 1),
    );

    let uc = eval_carry_tau(&base, c0 + hc, t0);
    let dc = eval_carry_tau(&base, c0 - hc, t0);
    let ut = eval_carry_tau(&base, c0, t0 + ht);
    let dt = eval_carry_tau(&base, c0, t0 - ht);

    let _guard = TapeScope::guard_with_capacity(262_144);
    let vc = TapeScope::with_active(|t| t.input(c0));
    let vt = TapeScope::with_active(|t| t.input(t0));
    let tv = eval_carry_tau(&base, vc, vt);

    for idx in 0..3 {
        let fd_c = (uc[idx] - dc[idx]) / (2.0 * hc);
        let fd_t = (ut[idx] - dt[idx]) / (2.0 * ht);
        let fd_cc = (d1_cp[idx].d[0] - d1_cm[idx].d[0]) / 2e-6;
        let fd_tt = (d1_tp[idx].d[1] - d1_tm[idx].d[1]) / 2e-6;
        let fd_ct = (d1_tp[idx].d[0] - d1_tm[idx].d[0]) / 2e-6;

        assert!((d1[idx].d[0] - fd_c).abs() < 1e-6 * (1.0 + fd_c.abs()));
        assert!((d1[idx].d[1] - fd_t).abs() < 1e-6 * (1.0 + fd_t.abs()));
        assert!((d2[idx].d2[0][0] - fd_cc).abs() < 1e-5 * (1.0 + fd_cc.abs()));
        assert!((d2[idx].d2[1][1] - fd_tt).abs() < 1e-5 * (1.0 + fd_tt.abs()));
        assert!((d2[idx].d2[0][1] - fd_ct).abs() < 1e-5 * (1.0 + fd_ct.abs()));

        let adj = TapeScope::gradient_from(tv[idx]);
        assert!((adj.gradient(vc) - d1[idx].d[0]).abs() < 1e-9 * (1.0 + d1[idx].d[0].abs()));
        assert!((adj.gradient(vt) - d1[idx].d[1]).abs() < 1e-9 * (1.0 + d1[idx].d[1].abs()));
    }
}

fn verify_bounds_ad_parity_on_marginals(marginals: &JointSpxVixMarginals<f64>, k0: f64, eps0: f64) {
    fn eval_vec<T: Real>(m_f64: &JointSpxVixMarginals<f64>, k: T, eps: T) -> Vec<T> {
        let m = lift_marginals::<T>(m_f64);
        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m,
                prior: JointSpxVixPrior::Product,
                epsilon: eps,
                max_iterations: 250,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: k },
        )
        .expect("bounds AD evaluation must succeed");
        let mut out = vec![
            rep.entropic_lower_objective,
            rep.entropic_upper_objective,
            rep.lower_primal_expectation,
        ];
        out.extend_from_slice(&rep.lower_hedge.static_spx_t1);
        out.extend_from_slice(&rep.lower_hedge.static_vix_t1);
        out.extend_from_slice(&rep.lower_hedge.static_spx_t2);
        out.extend_from_slice(&rep.lower_hedge.dynamic_spx_delta);
        out.extend_from_slice(&rep.lower_hedge.dynamic_var_hedge);
        out.extend_from_slice(&rep.lower_vanilla_portfolios.spx_t2.call_weights);
        out
    }

    let hk = 1e-5;
    let he = 2e-6;
    let d1 = eval_vec(
        marginals,
        Dual::<2>::variable(k0, 0),
        Dual::<2>::variable(eps0, 1),
    );
    let d2 = eval_vec(
        marginals,
        Dual2::<2>::variable(k0, 0),
        Dual2::<2>::variable(eps0, 1),
    );
    let uk = eval_vec(marginals, k0 + hk, eps0);
    let dk = eval_vec(marginals, k0 - hk, eps0);
    let ue = eval_vec(marginals, k0, eps0 + he);
    let de = eval_vec(marginals, k0, eps0 - he);
    let d1_kp = eval_vec(
        marginals,
        Dual::<2>::variable(k0 + 1e-6, 0),
        Dual::<2>::variable(eps0, 1),
    );
    let d1_km = eval_vec(
        marginals,
        Dual::<2>::variable(k0 - 1e-6, 0),
        Dual::<2>::variable(eps0, 1),
    );
    let d1_ep = eval_vec(
        marginals,
        Dual::<2>::variable(k0, 0),
        Dual::<2>::variable(eps0 + 1e-6, 1),
    );
    let d1_em = eval_vec(
        marginals,
        Dual::<2>::variable(k0, 0),
        Dual::<2>::variable(eps0 - 1e-6, 1),
    );

    let _guard = TapeScope::guard_with_capacity(262_144);
    let vk = TapeScope::with_active(|t| t.input(k0));
    let ve = TapeScope::with_active(|t| t.input(eps0));
    let tv = eval_vec(marginals, vk, ve);

    for idx in 0..d1.len() {
        let fd_k = (uk[idx] - dk[idx]) / (2.0 * hk);
        let fd_e = (ue[idx] - de[idx]) / (2.0 * he);
        let fd_kk = (d1_kp[idx].d[0] - d1_km[idx].d[0]) / 2e-6;
        let fd_ee = (d1_ep[idx].d[1] - d1_em[idx].d[1]) / 2e-6;
        let fd_ke = (d1_ep[idx].d[0] - d1_em[idx].d[0]) / 2e-6;

        assert!(
            (d1[idx].d[0] - fd_k).abs() < 1e-6 * (1.0 + fd_k.abs()),
            "out[{idx}] Dual d/dK mismatch: ad={}, fd={fd_k}",
            d1[idx].d[0]
        );
        assert!(
            (d1[idx].d[1] - fd_e).abs() < 1e-6 * (1.0 + fd_e.abs()),
            "out[{idx}] Dual d/deps mismatch: ad={}, fd={fd_e}",
            d1[idx].d[1]
        );
        assert!(
            (d2[idx].d2[0][0] - fd_kk).abs() < 1e-5 * (1.0 + fd_kk.abs()),
            "out[{idx}] Dual2 d2/dK2 mismatch: ad={}, fd={fd_kk}",
            d2[idx].d2[0][0]
        );
        assert!(
            (d2[idx].d2[1][1] - fd_ee).abs() < 1e-5 * (1.0 + fd_ee.abs()),
            "out[{idx}] Dual2 d2/deps2 mismatch: ad={}, fd={fd_ee}",
            d2[idx].d2[1][1]
        );
        assert!(
            (d2[idx].d2[0][1] - fd_ke).abs() < 1e-5 * (1.0 + fd_ke.abs()),
            "out[{idx}] Dual2 d2/dKdeps mismatch: ad={}, fd={fd_ke}",
            d2[idx].d2[0][1]
        );
        let adj = TapeScope::gradient_from(tv[idx]);
        assert!(
            (adj.gradient(vk) - d1[idx].d[0]).abs() < 1e-9 * (1.0 + d1[idx].d[0].abs()),
            "out[{idx}] TapeVar d/dK mismatch: tv={}, dual={}",
            adj.gradient(vk),
            d1[idx].d[0]
        );
        assert!(
            (adj.gradient(ve) - d1[idx].d[1]).abs() < 1e-9 * (1.0 + d1[idx].d[1].abs()),
            "out[{idx}] TapeVar d/deps mismatch: tv={}, dual={}",
            adj.gradient(ve),
            d1[idx].d[1]
        );
    }
}

fn solve_interior_w_on(s2_sup: &[f64], fi: f64, v2: f64, tau: f64) -> Vec<f64> {
    // Average LP vertices maximizing each coordinate to obtain strictly positive interior weights.
    let n = s2_sup.len();
    let breg = |s2: f64| (2.0 / tau) * ((s2 - fi) / fi - (s2 / fi).ln());
    let mut avg = vec![0.0; n];
    for target in 0..n {
        let mut lp = microlp::Problem::new(microlp::OptimizationDirection::Maximize);
        let vars: Vec<_> = (0..n)
            .map(|k| lp.add_var(if k == target { 1.0 } else { 0.0 }, (0.0, 1.0)))
            .collect();
        lp.add_constraint(
            vars.iter().map(|&v| (v, 1.0)),
            microlp::ComparisonOp::Eq,
            1.0,
        );
        lp.add_constraint(
            vars.iter().enumerate().map(|(k, &v)| (v, s2_sup[k] - fi)),
            microlp::ComparisonOp::Eq,
            0.0,
        );
        lp.add_constraint(
            vars.iter()
                .enumerate()
                .map(|(k, &v)| (v, breg(s2_sup[k]) - v2)),
            microlp::ComparisonOp::Eq,
            0.0,
        );
        let sol = lp.solve().unwrap().into_solution().unwrap();
        for (k, &v) in vars.iter().enumerate() {
            avg[k] += sol[v].max(0.0) / (n as f64);
        }
    }
    avg
}

#[test]
fn exact_gauge_nullspace_pinning_reducible_chain_and_face_only() {
    let tau = 0.25;

    // 1. Reducible SPX contact at K* = 100 with infeasible high-VIX cell (1, 1) on narrower component.
    let s2_a = vec![65.0, 80.0, 90.0, 96.0, 100.0, 104.0, 110.0, 118.0];
    let w_a00 = solve_interior_w_on(&s2_a[0..=4], 90.0, 0.15_f64.powi(2), tau);
    let w_a01 = solve_interior_w_on(&s2_a[0..=4], 90.0, 0.32_f64.powi(2), tau);
    let w_a10 = solve_interior_w_on(&s2_a[4..=7], 110.0, 0.15_f64.powi(2), tau);
    let mut r_a = vec![0.0; 8];
    for m in 0..5 {
        r_a[m] += 0.25 * w_a00[m] + 0.25 * w_a01[m];
    }
    for m in 0..4 {
        r_a[4 + m] += 0.50 * w_a10[m];
    }
    assert!(
        r_a.iter().all(|&p| p > 1e-3),
        "all 8 atoms must be strictly positive: {r_a:?}"
    );
    let m_a = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![90.0, 110.0],
            probabilities: vec![0.50, 0.50],
        },
        DiscreteMarginal {
            support: vec![0.15, 0.32],
            probabilities: vec![0.75, 0.25],
        },
        DiscreteMarginal {
            support: s2_a,
            probabilities: r_a,
        },
        tau,
    );
    let sum_a = validate_joint_spx_vix_marginals(&m_a).unwrap();
    assert_eq!(sum_a.interior_cells, 3);
    assert_eq!(sum_a.infeasible_cells, 1);
    let rep_a = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_a.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("reducible infeasible-cell bridge must converge");
    assert!(
        rep_a.reduced_hessian_min_singular_value / rep_a.reduced_hessian_max_singular_value > 1e-9,
        "reducible infeasible-cell reduced Hessian near-singular: min={}, max={}",
        rep_a.reduced_hessian_min_singular_value,
        rep_a.reduced_hessian_max_singular_value
    );
    assert!(rep_a.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_a.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_a.max_spx_t2_marginal_error < 1e-11);
    assert!(rep_a.max_conditional_spx_martingale_error < 1e-10);
    assert!(rep_a.max_conditional_vix_dispersion_error < 1e-10);
    verify_bounds_ad_parity_on_marginals(&m_a, 1.02, 0.05);

    // 2. Reducible 3-VIX chain: C_1 feasible on {v_0, v_1}, C_2 feasible on {v_1, v_2}.
    let s2_c = vec![75.0, 85.0, 90.0, 95.0, 100.0, 102.0, 118.0, 155.0];
    let w_c00 = solve_interior_w_on(&s2_c[0..=4], 90.0, 0.08_f64.powi(2), tau);
    let w_c01 = solve_interior_w_on(&s2_c[0..=4], 90.0, 0.20_f64.powi(2), tau);
    let w_c11 = solve_interior_w_on(&s2_c[4..=7], 110.0, 0.20_f64.powi(2), tau);
    let w_c12 = solve_interior_w_on(&s2_c[4..=7], 110.0, 0.32_f64.powi(2), tau);
    let mut r_c = vec![0.0; 8];
    for m in 0..5 {
        r_c[m] += 0.25 * w_c00[m] + 0.25 * w_c01[m];
    }
    for m in 0..4 {
        r_c[4 + m] += 0.25 * w_c11[m] + 0.25 * w_c12[m];
    }
    let m_chain = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![90.0, 110.0],
            probabilities: vec![0.50, 0.50],
        },
        DiscreteMarginal {
            support: vec![0.08, 0.20, 0.32],
            probabilities: vec![0.25, 0.50, 0.25],
        },
        DiscreteMarginal {
            support: s2_c,
            probabilities: r_c,
        },
        tau,
    );
    let sum_c = validate_joint_spx_vix_marginals(&m_chain).unwrap();
    assert_eq!(sum_c.interior_cells, 4);
    assert_eq!(sum_c.infeasible_cells, 2);
    let rep_c = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_chain.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("3-VIX chain bridge must converge");
    assert!(
        rep_c.reduced_hessian_min_singular_value / rep_c.reduced_hessian_max_singular_value > 1e-9,
        "3-VIX chain reduced Hessian near-singular: min={}, max={}",
        rep_c.reduced_hessian_min_singular_value,
        rep_c.reduced_hessian_max_singular_value
    );
    assert!(rep_c.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_c.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_c.max_spx_t2_marginal_error < 1e-11);
    verify_bounds_ad_parity_on_marginals(&m_chain, 1.01, 0.05);

    // 3. Boundary-face-only 3-atom SPX component: (0, 0) = Face1 { k0: 1 }, (0, 1) = Face2 { 0, 2 }.
    let breg = |s2: f64, f: f64| (2.0 / tau) * ((s2 - f) / f - (s2 / f).ln());
    let v_max_100 = (0.5 * breg(80.0, 100.0) + 0.5 * breg(120.0, 100.0)).sqrt();
    let m_face = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![100.0],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: vec![0.0, v_max_100],
            probabilities: vec![0.50, 0.50],
        },
        DiscreteMarginal {
            support: vec![80.0, 100.0, 120.0],
            probabilities: vec![0.25, 0.50, 0.25],
        },
        tau,
    );
    let sum_f = validate_joint_spx_vix_marginals(&m_face).unwrap();
    assert_eq!(sum_f.interior_cells, 0);
    assert_eq!(sum_f.boundary_face_cells, 2);
    let rep_f = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_face.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 150,
        tolerance: 1e-12,
    })
    .expect("face-only 3-atom bridge must converge");
    assert!(
        rep_f.reduced_hessian_min_singular_value / rep_f.reduced_hessian_max_singular_value > 1e-9,
        "face-only reduced Hessian near-singular: min={}, max={}",
        rep_f.reduced_hessian_min_singular_value,
        rep_f.reduced_hessian_max_singular_value
    );
    assert!((rep_f.prob(0, 0, 1) - 0.50).abs() < 1e-12);
    assert!((rep_f.prob(0, 1, 0) - 0.25).abs() < 1e-12);
    assert!((rep_f.prob(0, 1, 2) - 0.25).abs() < 1e-12);
    verify_bounds_ad_parity_on_marginals(&m_face, 1.05, 0.05);
}

#[test]
fn face2_dynamic_martingale_multiplier_gibbs_and_replication() {
    let tau = 0.25;
    let breg = |s2: f64, f: f64| (2.0 / tau) * ((s2 - f) / f - (s2 / f).ln());

    // 1. 2-atom SPX(T2) Face2 grid: ForwardStartSpxCall { rel_strike: 1.0 } is 100% replicable.
    let v_max_100 = (0.5 * breg(80.0, 100.0) + 0.5 * breg(120.0, 100.0)).sqrt();
    let m2 = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![100.0],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: vec![v_max_100],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: vec![80.0, 120.0],
            probabilities: vec![0.5, 0.5],
        },
        tau,
    );
    let payoff = JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: 1.0 };
    let rep = solve_joint_spx_vix_mot_bounds(
        &JointSpxVixMotBoundsSpec {
            marginals: m2.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: 0.05,
            max_iterations: 150,
            tolerance: 1e-12,
            certify_lp: true,
        },
        &payoff,
    )
    .expect("2-atom Face2 bounds must succeed");
    assert!((rep.lower_primal_expectation - 0.10).abs() < 1e-12);
    assert!((rep.upper_primal_expectation - 0.10).abs() < 1e-12);
    assert!(
        (rep.lower_hedge.dynamic_spx_delta[0] - 0.005).abs() < 1e-12,
        "expected dynamic_spx_delta = 0.005, got {}",
        rep.lower_hedge.dynamic_spx_delta[0]
    );
    assert!(
        (rep.upper_hedge.dynamic_spx_delta[0] - 0.005).abs() < 1e-12,
        "expected upper dynamic_spx_delta = 0.005, got {}",
        rep.upper_hedge.dynamic_spx_delta[0]
    );
    assert_eq!(rep.lower_hedge.dynamic_var_hedge[0], 0.0);
    assert_eq!(rep.upper_hedge.dynamic_var_hedge[0], 0.0);
    for (k, &g_expected) in [0.0, 0.20].iter().enumerate() {
        assert!((rep.lower_hedge.evaluate_triple(&m2, 0, 0, k) - g_expected).abs() < 1e-12);
        assert!((rep.upper_hedge.evaluate_triple(&m2, 0, 0, k) - g_expected).abs() < 1e-12);
    }
    // Under LognormalTransition prior, delta_s -> 0.005 as eps -> 0 (exact Gibbs shift O(eps)).
    let rep_ln = solve_joint_spx_vix_mot_bounds(
        &JointSpxVixMotBoundsSpec {
            marginals: m2.clone(),
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: 1e-3,
            max_iterations: 150,
            tolerance: 1e-12,
            certify_lp: false,
        },
        &payoff,
    )
    .expect("2-atom Face2 LognormalTransition bounds must succeed");
    assert!((rep_ln.lower_hedge.dynamic_spx_delta[0] - 0.005).abs() < 2e-5);
    assert!((rep_ln.upper_hedge.dynamic_spx_delta[0] - 0.005).abs() < 2e-5);
    // Verify AD of Face2 dynamic_spx_delta wrt rel_strike (exact d(delta_s)/dK = -1/40 = -0.025).
    let rep_d2 = solve_joint_spx_vix_mot_bounds(
        &JointSpxVixMotBoundsSpec {
            marginals: lift_marginals::<Dual2<1>>(&m2),
            prior: JointSpxVixPrior::Product,
            epsilon: Dual2::from_f64(0.05),
            max_iterations: 150,
            tolerance: 1e-12,
            certify_lp: false,
        },
        &JointSpxVixPayoff::ForwardStartSpxCall {
            rel_strike: Dual2::variable(1.0, 0),
        },
    )
    .unwrap();
    assert!((rep_d2.lower_hedge.dynamic_spx_delta[0].d1[0] - (-0.025)).abs() < 1e-12);
    assert!(rep_d2.lower_hedge.dynamic_spx_delta[0].d2[0][0].abs() < 1e-12);

    // 2. Asymmetric-weight Face2 cell: verify exact Gibbs identity pi* = pi_0 * exp((H - g) / eps).
    let w_lo = (120.0 - 95.0) / (120.0 - 80.0);
    let w_hi = 1.0 - w_lo;
    let v_max_95 = (w_lo * breg(80.0, 95.0) + w_hi * breg(120.0, 95.0)).sqrt();
    let m_asym = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![95.0],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: vec![v_max_95],
            probabilities: vec![1.0],
        },
        DiscreteMarginal {
            support: vec![80.0, 120.0],
            probabilities: vec![w_lo, w_hi],
        },
        tau,
    );
    let eps = 0.08;
    let g_fn = |s1: f64, v: f64, s2: f64| (s2 / s1 - 0.92).max(0.0) * (1.0 + v);
    let br = solve_joint_spx_vix_schrodinger_bridge_with_payoff(
        &JointSpxVixBridgeSpec {
            marginals: m_asym.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: eps,
            max_iterations: 150,
            tolerance: 1e-12,
        },
        g_fn,
    )
    .unwrap();
    for k in 0..2 {
        let pi0 = m_asym.spx_t1.probabilities[0]
            * m_asym.vix_t1.probabilities[0]
            * m_asym.spx_t2.probabilities[k];
        let h_val = br.dual_hedge.evaluate_triple(&m_asym, 0, 0, k);
        let g_val = g_fn(95.0, v_max_95, m_asym.spx_t2.support[k]);
        let gibbs = pi0 * ((h_val - g_val) / eps).exp();
        assert!(
            (br.prob(0, 0, k) - gibbs).abs() < 1e-12,
            "Face2 Gibbs identity mismatch at k={k}: pi={}, gibbs={gibbs}",
            br.prob(0, 0, k)
        );
    }
}

#[test]
fn extreme_lognormal_transition_low_vix_convergence() {
    for &v_low in &[0.005_f64, 0.002_f64] {
        let spec = TwoRegimeSpxVixSpec {
            forward_t1: 100.0,
            t1: 0.25,
            tau: 30.0 / 365.0,
            carry_factor: 1.0,
            spx_t1_vol: 0.20,
            n_spx_t1: 3,
            vix_levels: vec![v_low, 0.25],
            spot_vol_leverage: -0.9,
            n_spx_t2: 5,
            spx_t2_z_max: 4.5,
        };
        let (marginals, _) = build_two_regime_spx_vix_marginals(&spec)
            .expect("low-VIX two-regime generator must succeed");
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: marginals.clone(),
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: 1.0,
            max_iterations: 250,
            tolerance: 1e-12,
        })
        .unwrap_or_else(|e| panic!("LognormalTransition bridge failed at v_low={v_low}: {e:?}"));
        assert!(
            rep.max_spx_t1_marginal_error < 1e-11,
            "v_low={v_low} s1 err: {}",
            rep.max_spx_t1_marginal_error
        );
        assert!(
            rep.max_vix_t1_marginal_error < 1e-11,
            "v_low={v_low} v err: {}",
            rep.max_vix_t1_marginal_error
        );
        assert!(
            rep.max_spx_t2_marginal_error < 1e-11,
            "v_low={v_low} s2 err: {}",
            rep.max_spx_t2_marginal_error
        );
        assert!(rep.max_conditional_spx_martingale_error < 1e-10);
        assert!(rep.max_conditional_vix_dispersion_error < 1e-10);
        assert!(rep.reduced_hessian_min_singular_value > 0.0);
        assert!((rep.objective_value - rep.kl_divergence).abs() < 1e-10);
    }
}

#[test]
fn zero_prob_padding_full_grid_lp_domination_and_vanilla_portfolios() {
    let tau = 0.25;
    let breg = |s2: f64, f: f64| (2.0 / tau) * ((s2 - f) / f - (s2 / f).ln());
    let s2_act = [80.0, 90.0, 100.0, 110.0, 120.0];
    let v_hi = (0.5 * breg(80.0, 100.0) + 0.5 * breg(120.0, 100.0)).sqrt();
    let v_lo = 0.20_f64;

    let w_90 = solve_w_on(&s2_act, 90.0, v_lo * v_lo, tau);
    let w_100 = solve_w_on(&s2_act, 100.0, v_lo * v_lo, tau);
    let w_110 = solve_w_on(&s2_act, 110.0, v_lo * v_lo, tau);
    let mut r_act = [0.0; 5];
    for k in 0..5 {
        r_act[k] = 0.25 * w_90[k] + 0.25 * w_100[k] + 0.25 * w_110[k];
    }
    r_act[0] += 0.125;
    r_act[4] += 0.125;

    // Pad with zero-probability atoms at both outer tails and interior strikes on all 3 slices.
    let marginals = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![85.0, 90.0, 95.0, 100.0, 110.0, 115.0],
            probabilities: vec![0.0, 0.25, 0.0, 0.50, 0.25, 0.0],
        },
        DiscreteMarginal {
            support: vec![0.05, v_lo, 0.30, v_hi, 0.90],
            probabilities: vec![0.0, 0.75, 0.0, 0.25, 0.0],
        },
        DiscreteMarginal {
            support: vec![70.0, 80.0, 90.0, 95.0, 100.0, 110.0, 120.0, 130.0],
            probabilities: vec![
                0.0, r_act[0], r_act[1], 0.0, r_act[2], r_act[3], r_act[4], 0.0,
            ],
        },
        tau,
    );
    let payoff = |s1: f64, v: f64, s2: f64| (s2 / s1 - 1.0).max(0.0) * v;

    let lp_direct = certify_joint_spx_vix_mot_lp(&marginals, payoff).unwrap();
    let bounds_rep = solve_joint_spx_vix_mot_bounds_with_payoff(
        &JointSpxVixMotBoundsSpec {
            marginals: marginals.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: 0.02,
            max_iterations: 200,
            tolerance: 1e-12,
            certify_lp: true,
        },
        payoff,
    )
    .unwrap();
    let lp_bounds = bounds_rep.lp_certification.as_ref().unwrap();

    for lp in [&lp_direct, lp_bounds] {
        assert!(lp.lower_duality_gap < 1e-9);
        assert!(lp.upper_duality_gap < 1e-9);
        assert!(lp.max_sub_replication_violation < 1e-9);
        assert!(lp.max_super_replication_violation < 1e-9);
        assert_all_triples_dominated(&marginals, &payoff, lp, 1e-9);

        // Verify StaticVanillaPortfolio reproduces the dominating hedge across ALL grid triples,
        // including zero-probability atoms.
        for (i, &s1) in marginals.spx_t1.support.iter().enumerate() {
            let f1 = marginals.forward_spx_t1(i);
            for (j, &v) in marginals.vix_t1.support.iter().enumerate() {
                for (k, &s2) in marginals.spx_t2.support.iter().enumerate() {
                    let g = payoff(s1, v, s2);
                    let ds = s2 - f1;
                    let dv = -(2.0 / tau) * (s2 / f1).ln() - v * v;
                    let lo_port = lp.lower_vanilla_portfolios.spx_t1.evaluate(s1)
                        + lp.lower_vanilla_portfolios.vix_t1.evaluate(v)
                        + lp.lower_vanilla_portfolios.spx_t2.evaluate(s2)
                        + lp.lower_hedge.delta_s(i, j) * ds
                        + lp.lower_hedge.delta_v(i, j) * dv;
                    let hi_port = lp.upper_vanilla_portfolios.spx_t1.evaluate(s1)
                        + lp.upper_vanilla_portfolios.vix_t1.evaluate(v)
                        + lp.upper_vanilla_portfolios.spx_t2.evaluate(s2)
                        + lp.upper_hedge.delta_s(i, j) * ds
                        + lp.upper_hedge.delta_v(i, j) * dv;
                    assert!(
                        lo_port <= g + 1e-9,
                        "lower vanilla portfolio violated at ({i},{j},{k}): {lo_port} > {g}"
                    );
                    assert!(
                        hi_port + 1e-9 >= g,
                        "upper vanilla portfolio violated at ({i},{j},{k}): {hi_port} < {g}"
                    );
                }
            }
        }
    }

    // Payoff returning NaN on a zero-probability atom must be rejected as NonFinite.
    let err_nan = certify_joint_spx_vix_mot_lp(&marginals, |_, _, s2| {
        if (s2 - 130.0).abs() < 1e-9 {
            f64::NAN
        } else {
            0.0
        }
    })
    .unwrap_err();
    assert_eq!(err_nan, JointSpxVixMotError::NonFinite);
}

#[test]
fn discretization_helpers_high_vol_tight_forward_and_expiry_validation() {
    // 1. Two-regime generator with high VIX and long tau must size tails so V_max^2(i) > v_max^2.
    let (m_hi, _) = build_two_regime_spx_vix_marginals(&TwoRegimeSpxVixSpec {
        forward_t1: 100.0,
        t1: 0.5,
        tau: 2.0,
        carry_factor: 1.0,
        spx_t1_vol: 0.30,
        n_spx_t1: 3,
        vix_levels: vec![0.20, 2.50],
        spot_vol_leverage: -0.8,
        n_spx_t2: 5,
        spx_t2_z_max: 1.6,
    })
    .expect("high-VIX long-tau two-regime generator must succeed");
    let rep_hi = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_hi,
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("high-VIX long-tau bridge must converge");
    assert!(rep_hi.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_hi.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_hi.max_spx_t2_marginal_error < 1e-11);

    // 2. The two expiries must span the stated VIX horizon.
    let tau = 30.0 / 365.0;
    for t2_bad in [0.25, 0.15, 0.5] {
        let err = discretize_parametric_spx_vix_marginals(
            100.0,
            1.0,
            tau,
            SpxSmileSpec::FlatVol {
                expiry: 0.25,
                vol: 0.20,
            },
            SpxSmileSpec::FlatVol {
                expiry: t2_bad,
                vol: 0.22,
            },
            0.5,
            3,
            3,
            9,
            3.0,
        )
        .unwrap_err();
        assert!(matches!(err, JointSpxVixMotError::InvalidInput(_)));
    }

    // 3. Tight forward-vol FlatVol smiles must preserve strict discrete convex order and calibrate.
    let m_tight = discretize_parametric_spx_vix_marginals(
        100.0,
        1.0,
        tau,
        SpxSmileSpec::FlatVol {
            expiry: 0.25,
            vol: 0.20,
        },
        SpxSmileSpec::FlatVol {
            expiry: 0.25 + tau,
            vol: 0.185,
        },
        0.5,
        3,
        3,
        11,
        3.0,
    )
    .expect("tight forward-vol discretization must preserve convex order");
    for &s1 in &m_tight.spx_t1.support {
        assert!(
            m_tight
                .spx_t2
                .support
                .iter()
                .any(|&s2| (s2 - s1).abs() < 1e-10),
            "SPX(T2) support must contain fwd1 atom {s1}"
        );
    }
    let rep_tight = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_tight,
        prior: JointSpxVixPrior::LognormalTransition,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("tight forward-vol bridge must converge");
    assert!(rep_tight.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_tight.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_tight.max_spx_t2_marginal_error < 1e-11);

    // 4. High VIX vol-of-vol with compact SPX(T2) grid (n1=5, nv=5, n2=9) must have V_min(i)=0 and calibrate.
    let m_vov = discretize_parametric_spx_vix_marginals(
        100.0,
        1.0,
        tau,
        SpxSmileSpec::FlatVol {
            expiry: 0.25,
            vol: 0.20,
        },
        SpxSmileSpec::FlatVol {
            expiry: 0.25 + tau,
            vol: 0.21,
        },
        1.0,
        5,
        5,
        9,
        3.0,
    )
    .expect("high vol-of-vol compact grid discretization must succeed");
    let rep_vov = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_vov,
        prior: JointSpxVixPrior::LognormalTransition,
        epsilon: 1.0,
        max_iterations: 250,
        tolerance: 1e-12,
    })
    .expect("high vol-of-vol compact grid bridge must converge");
    assert!(rep_vov.max_spx_t1_marginal_error < 1e-11);
    assert!(rep_vov.max_vix_t1_marginal_error < 1e-11);
    assert!(rep_vov.max_spx_t2_marginal_error < 1e-11);
}

#[test]
fn full_grid_product_cap_rejects_oversized_zero_padded_grids() {
    let make_padded = |len: usize, start: f64| DiscreteMarginal {
        support: (0..len).map(|i| start + i as f64).collect(),
        probabilities: (0..len).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect(),
    };
    // Only 1 active triple, yet n1 * nv * n2 = 100 * 100 * 21 = 210_000 > 200_000.
    let oversized = JointSpxVixMarginals::new(
        make_padded(100, 100.0),
        make_padded(100, 0.0),
        make_padded(21, 100.0),
        0.25,
    );
    assert!(matches!(
        validate_joint_spx_vix_marginals(&oversized).unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));
    assert!(matches!(
        certify_joint_spx_vix_mot_lp(&oversized, |_, _, _| 0.0).unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));
    assert!(matches!(
        discretize_parametric_spx_vix_marginals(
            100.0,
            1.0,
            30.0 / 365.0,
            SpxSmileSpec::FlatVol {
                expiry: 0.25,
                vol: 0.20,
            },
            SpxSmileSpec::FlatVol {
                expiry: 0.25 + 30.0 / 365.0,
                vol: 0.21,
            },
            0.5,
            100,
            100,
            21,
            3.0,
        )
        .unwrap_err(),
        JointSpxVixMotError::InvalidInput(_)
    ));
}

#[test]
fn tiny_vix_lognormal_transition_cancellation_floor_convergence() {
    for &(v_low, n_spx_t2) in &[
        (1e-4_f64, 5usize),
        (1e-4_f64, 15usize),
        (1e-4_f64, 60usize),
        (1e-4_f64, 200usize),
        (1e-5_f64, 5usize),
        (1e-5_f64, 15usize),
        (1e-5_f64, 60usize),
        (1e-5_f64, 200usize),
        (1e-6_f64, 5usize),
        (1e-6_f64, 15usize),
        (1e-6_f64, 60usize),
        (1e-6_f64, 200usize),
        (1e-8_f64, 60usize),
        (1e-8_f64, 200usize),
    ] {
        let spec = TwoRegimeSpxVixSpec {
            forward_t1: 100.0,
            t1: 0.25,
            tau: 30.0 / 365.0,
            carry_factor: 1.0,
            spx_t1_vol: 0.20,
            n_spx_t1: 3,
            vix_levels: vec![v_low, 0.25],
            spot_vol_leverage: -0.9,
            n_spx_t2,
            spx_t2_z_max: 4.5,
        };
        let (marginals, _) = build_two_regime_spx_vix_marginals(&spec)
            .unwrap_or_else(|e| panic!("generator failed at v_low={v_low}, n2={n_spx_t2}: {e:?}"));
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals,
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: 1.0,
            max_iterations: 300,
            tolerance: 1e-12,
        })
        .unwrap_or_else(|e| panic!("bridge failed at v_low={v_low}, n2={n_spx_t2}: {e:?}"));
        assert!(
            rep.max_spx_t1_marginal_error < 1e-11
                && rep.max_vix_t1_marginal_error < 1e-11
                && rep.max_spx_t2_marginal_error < 1e-11,
            "marginal errors at v_low={v_low}, n2={n_spx_t2}: s1={}, v={}, s2={}",
            rep.max_spx_t1_marginal_error,
            rep.max_vix_t1_marginal_error,
            rep.max_spx_t2_marginal_error
        );
        assert!(
            rep.max_conditional_spx_martingale_error < 1e-11,
            "cond mart err at v_low={v_low}, n2={n_spx_t2}: {}",
            rep.max_conditional_spx_martingale_error
        );
        assert!(
            rep.max_conditional_vix_dispersion_error < 1e-11,
            "cond vix err at v_low={v_low}, n2={n_spx_t2}: {}",
            rep.max_conditional_vix_dispersion_error
        );
        assert!(rep.reduced_hessian_min_singular_value > 0.0);
        assert!((rep.objective_value - rep.kl_divergence).abs() < 1e-10);
    }

    // Ultra-tiny VIX regime (v_low = 1e-8): generator and bridge must both succeed with < 1e-11 errors.
    for n_spx_t2 in [5usize, 15usize] {
        let spec_tiny = TwoRegimeSpxVixSpec {
            forward_t1: 100.0,
            t1: 0.25,
            tau: 30.0 / 365.0,
            carry_factor: 1.0,
            spx_t1_vol: 0.20,
            n_spx_t1: 3,
            vix_levels: vec![1e-8, 0.25],
            spot_vol_leverage: -0.9,
            n_spx_t2,
            spx_t2_z_max: 4.5,
        };
        let (m_tiny, gen_c) = build_two_regime_spx_vix_marginals(&spec_tiny)
            .expect("v_low = 1e-8 two-regime generator must succeed");
        let (n1, nv, n2) = (
            m_tiny.spx_t1.support.len(),
            m_tiny.vix_t1.support.len(),
            m_tiny.spx_t2.support.len(),
        );
        for i in 0..n1 {
            let fi = m_tiny.forward_spx_t1(i);
            for j in 0..nv {
                let v2 = m_tiny.vix_t1.support[j] * m_tiny.vix_t1.support[j];
                let base = (i * nv + j) * n2;
                let mass: f64 = gen_c[base..base + n2].iter().sum();
                let cond_s: f64 = (0..n2)
                    .map(|k| gen_c[base + k] * (m_tiny.spx_t2.support[k] - fi))
                    .sum::<f64>()
                    / mass;
                let cond_v: f64 = (0..n2)
                    .map(|k| {
                        let s2 = m_tiny.spx_t2.support[k];
                        gen_c[base + k] * (-(2.0 / m_tiny.tau) * (s2 / fi).ln() - v2)
                    })
                    .sum::<f64>()
                    / mass;
                assert!(
                    cond_s.abs() < 1e-11,
                    "v_low=1e-8 n2={n_spx_t2} gen cond_s[{i},{j}]={cond_s}"
                );
                assert!(
                    cond_v.abs() < 1e-11,
                    "v_low=1e-8 n2={n_spx_t2} gen cond_v[{i},{j}]={cond_v}"
                );
            }
        }
        let rep_tiny = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m_tiny,
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: 1.0,
            max_iterations: 300,
            tolerance: 1e-12,
        })
        .expect("v_low = 1e-8 bridge must succeed");
        assert!(rep_tiny.max_conditional_spx_martingale_error < 1e-11);
        assert!(rep_tiny.max_conditional_vix_dispersion_error < 1e-11);
    }
}

#[test]
fn tight_hall_cut_pruning_well_conditioned_hessian_and_ad_parity() {
    let tau = 0.25;

    // 1. Irreducible SPX grid with tight upper Hall cut: (0,1) infeasible forces (1,0) == 0.
    let s2_irr = [80.0, 90.0, 100.0, 110.0, 120.0];
    let w_85 = solve_interior_w_on(&s2_irr, 85.0, 0.20 * 0.20, tau);
    let w_100 = solve_interior_w_on(&s2_irr, 100.0, 0.35 * 0.35, tau);
    let r_irr: Vec<f64> = (0..5).map(|k| 0.65 * w_85[k] + 0.35 * w_100[k]).collect();
    let m_irr = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![85.0, 100.0],
            probabilities: vec![0.65, 0.35],
        },
        DiscreteMarginal {
            support: vec![0.20, 0.35],
            probabilities: vec![0.65, 0.35],
        },
        DiscreteMarginal {
            support: s2_irr.to_vec(),
            probabilities: r_irr,
        },
        tau,
    );
    let sum_irr = validate_joint_spx_vix_marginals(&m_irr).expect("irreducible tight cut valid");
    assert_eq!(sum_irr.infeasible_cells, 2);
    assert_eq!(sum_irr.interior_cells, 2);
    let rep_irr = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_irr.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("irreducible tight Hall cut bridge must converge");
    let cond_irr =
        rep_irr.reduced_hessian_min_singular_value / rep_irr.reduced_hessian_max_singular_value;
    assert!(
        cond_irr > 1e-6,
        "irreducible tight cut min_sv/max_sv = {cond_irr}"
    );
    for k in 0..5 {
        assert_eq!(rep_irr.prob(1, 0, k), 0.0);
    }
    verify_bounds_ad_parity_on_marginals(&m_irr, 1.01, 0.05);

    // Feasible (tau, V) scaling AD parity (V(t) = V_0 * sqrt(tau_0 / t) preserves E[V^2] * tau):
    fn eval_scaled_tau<T: Real>(base: &JointSpxVixMarginals<f64>, tau_t: T) -> Vec<T> {
        let mut m = lift_marginals::<T>(base);
        let scale = (T::from_f64(base.tau) / tau_t).sqrt();
        for v in &mut m.vix_t1.support {
            *v *= scale;
        }
        m.tau = tau_t;
        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m,
                prior: JointSpxVixPrior::Product,
                epsilon: T::from_f64(0.05),
                max_iterations: 200,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &JointSpxVixPayoff::ForwardStartSpxCall {
                rel_strike: T::from_f64(1.01),
            },
        )
        .expect("feasible (tau, V) scaled bounds must converge");
        let mut out = vec![rep.entropic_lower_objective, rep.entropic_upper_objective];
        out.extend_from_slice(&rep.lower_hedge.static_spx_t1);
        out.extend_from_slice(&rep.lower_hedge.static_spx_t2);
        out
    }
    let ht = 1e-5;
    let d1_t = eval_scaled_tau(&m_irr, Dual::<1>::variable(tau, 0));
    let d2_t = eval_scaled_tau(&m_irr, Dual2::<1>::variable(tau, 0));
    let up_t = eval_scaled_tau(&m_irr, tau + ht);
    let dn_t = eval_scaled_tau(&m_irr, tau - ht);
    let d1_tp = eval_scaled_tau(&m_irr, Dual::<1>::variable(tau + 1e-6, 0));
    let d1_tm = eval_scaled_tau(&m_irr, Dual::<1>::variable(tau - 1e-6, 0));
    let _guard = TapeScope::guard_with_capacity(262_144);
    let vt = TapeScope::with_active(|t| t.input(tau));
    let tv_t = eval_scaled_tau(&m_irr, vt);
    for idx in 0..d1_t.len() {
        let fd = (up_t[idx] - dn_t[idx]) / (2.0 * ht);
        let fd2 = (d1_tp[idx].d[0] - d1_tm[idx].d[0]) / 2e-6;
        assert!(
            (d1_t[idx].d[0] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "tau-scaled out[{idx}] Dual mismatch: ad={}, fd={fd}",
            d1_t[idx].d[0]
        );
        assert!(
            (d2_t[idx].d2[0][0] - fd2).abs() < 1e-5 * (1.0 + fd2.abs()),
            "tau-scaled out[{idx}] Dual2 mismatch: ad={}, fd2={fd2}",
            d2_t[idx].d2[0][0]
        );
        let g_tv = TapeScope::gradient_from(tv_t[idx]).gradient(vt);
        assert!(
            (g_tv - d1_t[idx].d[0]).abs() < 1e-9 * (1.0 + d1_t[idx].d[0].abs()),
            "tau-scaled out[{idx}] TapeVar mismatch: tv={g_tv}, dual={}",
            d1_t[idx].d[0]
        );
    }

    // 2. Reducible two-component SPX grid with tight Hall cut: (1,1) infeasible forces (0,0) == 0.
    let s2_left = [65.0, 80.0, 90.0, 96.0, 100.0];
    let s2_right = [100.0, 104.0, 110.0, 118.0];
    let w_90 = solve_interior_w_on(&s2_left, 90.0, 0.32 * 0.32, tau);
    let w_110 = solve_interior_w_on(&s2_right, 110.0, 0.15 * 0.15, tau);
    let s2_red = vec![65.0, 80.0, 90.0, 96.0, 100.0, 104.0, 110.0, 118.0];
    let r_red = vec![
        0.25 * w_90[0],
        0.25 * w_90[1],
        0.25 * w_90[2],
        0.25 * w_90[3],
        0.25 * w_90[4] + 0.75 * w_110[0],
        0.75 * w_110[1],
        0.75 * w_110[2],
        0.75 * w_110[3],
    ];
    let m_red = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![90.0, 110.0],
            probabilities: vec![0.25, 0.75],
        },
        DiscreteMarginal {
            support: vec![0.15, 0.32],
            probabilities: vec![0.75, 0.25],
        },
        DiscreteMarginal {
            support: s2_red,
            probabilities: r_red,
        },
        tau,
    );
    let sum_red = validate_joint_spx_vix_marginals(&m_red).expect("reducible tight cut valid");
    assert_eq!(sum_red.infeasible_cells, 2);
    assert_eq!(sum_red.interior_cells, 2);
    let rep_red = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m_red.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.0,
        max_iterations: 200,
        tolerance: 1e-12,
    })
    .expect("reducible tight Hall cut bridge must converge");
    let cond_red =
        rep_red.reduced_hessian_min_singular_value / rep_red.reduced_hessian_max_singular_value;
    assert!(
        cond_red > 1e-6,
        "reducible tight cut min_sv/max_sv = {cond_red}"
    );
    for k in 0..8 {
        assert_eq!(rep_red.prob(0, 0, k), 0.0);
    }
    verify_bounds_ad_parity_on_marginals(&m_red, 1.01, 0.05);

    // 3. Strictly violated bipartite Hall cut with exact E[V^2] log-contract match must be rejected.
    let mut m_bad = m_irr.clone();
    let target_ev2 = 0.65 * 0.20 * 0.20 + 0.35 * 0.35 * 0.35;
    let v1_bad = 0.32_f64;
    let v0_bad = ((target_ev2 - 0.40 * v1_bad * v1_bad) / 0.60).sqrt();
    m_bad.vix_t1.support = vec![v0_bad, v1_bad];
    m_bad.vix_t1.probabilities = vec![0.60, 0.40];
    assert_eq!(
        validate_joint_spx_vix_marginals(&m_bad).unwrap_err(),
        JointSpxVixMotError::InfeasibleJointMarginals
    );
}

#[test]
fn reducible_spx_close_vix_atoms_null_tol_and_adaptive_trust_region() {
    let tau = 30.0 / 365.0;
    let s2_left = [75.0, 85.0, 90.0, 100.0];
    let s2_right = [100.0, 110.0, 115.0, 125.0];
    let s2_all = vec![75.0, 85.0, 90.0, 100.0, 110.0, 115.0, 125.0];

    for &(v0, v1) in &[
        (0.001_f64, 0.002_f64),
        (0.2000_f64, 0.20001_f64),
        (0.002_f64, 0.005_f64),
    ] {
        let wl0 = solve_interior_w_on(&s2_left, 90.0, v0 * v0, tau);
        let wl1 = solve_interior_w_on(&s2_left, 90.0, v1 * v1, tau);
        let wr0 = solve_interior_w_on(&s2_right, 110.0, v0 * v0, tau);
        let wr1 = solve_interior_w_on(&s2_right, 110.0, v1 * v1, tau);
        // Asymmetric (i, j) weights force nonzero anti-symmetric log-contract mode u_2.
        let (p00, p01, p10, p11) = (0.35, 0.15, 0.15, 0.35);
        let mut r = vec![0.0; 7];
        for k in 0..4 {
            r[k] += p00 * wl0[k] + p01 * wl1[k];
            r[k + 3] += p10 * wr0[k] + p11 * wr1[k];
        }
        let m = JointSpxVixMarginals::new(
            DiscreteMarginal {
                support: vec![90.0, 110.0],
                probabilities: vec![p00 + p01, p10 + p11],
            },
            DiscreteMarginal {
                support: vec![v0, v1],
                probabilities: vec![p00 + p10, p01 + p11],
            },
            DiscreteMarginal {
                support: s2_all.clone(),
                probabilities: r,
            },
            tau,
        );
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m,
            prior: JointSpxVixPrior::Product,
            epsilon: 1.0,
            max_iterations: 300,
            tolerance: 1e-12,
        })
        .unwrap_or_else(|e| panic!("reducible close-VIX bridge failed for V=[{v0}, {v1}]: {e:?}"));
        assert!(
            rep.outer_iterations < 300,
            "V=[{v0}, {v1}] used {} outer iterations",
            rep.outer_iterations
        );
        assert!(
            rep.max_spx_t1_marginal_error < 1e-11
                && rep.max_vix_t1_marginal_error < 1e-11
                && rep.max_spx_t2_marginal_error < 1e-11,
            "V=[{v0}, {v1}] marginal errors: s1={}, v={}, s2={}",
            rep.max_spx_t1_marginal_error,
            rep.max_vix_t1_marginal_error,
            rep.max_spx_t2_marginal_error
        );
        assert!(
            rep.max_conditional_spx_martingale_error < 1e-10,
            "V=[{v0}, {v1}] cond_spx_mart={}",
            rep.max_conditional_spx_martingale_error
        );
        assert!(
            rep.max_conditional_vix_dispersion_error < 1e-11,
            "V=[{v0}, {v1}] cond_vix_disp={}",
            rep.max_conditional_vix_dispersion_error
        );
        assert!(rep.reduced_hessian_min_singular_value > 0.0);
    }
}

#[test]
fn lognormal_prior_smooth_floor_and_var_continuity_ad_parity() {
    // 1. Calm-market TwoRegimeSpxVixSpec where cell (0, 0) tail atom k = 14 sits at -500.
    let calm_spec = TwoRegimeSpxVixSpec {
        forward_t1: 100.0,
        t1: 0.25,
        tau: 30.0 / 365.0,
        carry_factor: 1.0,
        spx_t1_vol: 0.20,
        n_spx_t1: 3,
        vix_levels: vec![0.09635550, 0.25],
        spot_vol_leverage: -0.9,
        n_spx_t2: 15,
        spx_t2_z_max: 4.5,
    };
    let (calm_base, _) =
        build_two_regime_spx_vix_marginals(&calm_spec).expect("calm-market marginals valid");

    fn eval_calm_bounds<T: Real>(base: &JointSpxVixMarginals<f64>, theta: T) -> Vec<T> {
        let mut m = lift_marginals::<T>(base);
        let (p0, p1, p2) = (
            m.spx_t1.probabilities[0],
            m.spx_t1.probabilities[1],
            m.spx_t1.probabilities[2],
        );
        let (s0_0, s1_0, s2_0) = (
            m.spx_t1.support[0],
            m.spx_t1.support[1],
            m.spx_t1.support[2],
        );
        let dln0 = (theta / s0_0).ln_1p();
        let mut ds1 = T::zero();
        for _ in 0..8 {
            let ds2 = -(p0 * theta + p1 * ds1) / p2;
            let f = p0 * dln0 + p1 * (ds1 / s1_0).ln_1p() + p2 * (ds2 / s2_0).ln_1p();
            let df = p1 / (s1_0 + ds1) - p1 / (s2_0 + ds2);
            ds1 -= f / df;
        }
        let ds2 = -(p0 * theta + p1 * ds1) / p2;
        m.spx_t1.support[0] = s0_0 + theta;
        m.spx_t1.support[1] = s1_0 + ds1;
        m.spx_t1.support[2] = s2_0 + ds2;

        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m,
                prior: JointSpxVixPrior::LognormalTransition,
                epsilon: T::from_f64(0.003),
                max_iterations: 300,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &JointSpxVixPayoff::ConditionalVarianceCall {
                spx_threshold: None,
                var_strike: T::from_f64(0.04),
            },
        )
        .expect("calm-market bounds solve must succeed");
        vec![
            rep.entropic_upper_objective,
            rep.upper_primal_expectation,
            rep.upper_hedge.dynamic_var_hedge[0],
            rep.entropic_lower_objective,
            rep.lower_hedge.dynamic_var_hedge[0],
        ]
    }

    let h_calm = 1e-4;
    let h_d1 = 1e-4;
    let d1_c = eval_calm_bounds(&calm_base, Dual::<1>::variable(0.0, 0));
    let d2_c = eval_calm_bounds(&calm_base, Dual2::<1>::variable(0.0, 0));
    let c_p = eval_calm_bounds(&calm_base, h_calm);
    let c_0 = eval_calm_bounds(&calm_base, 0.0);
    let c_m = eval_calm_bounds(&calm_base, -h_calm);
    let d1_cp = eval_calm_bounds(&calm_base, Dual::<1>::variable(h_d1, 0));
    let d1_cm = eval_calm_bounds(&calm_base, Dual::<1>::variable(-h_d1, 0));
    let _guard = TapeScope::guard_with_capacity(524_288);
    let v_th = TapeScope::with_active(|t| t.input(0.0));
    let tv_c = eval_calm_bounds(&calm_base, v_th);

    for idx in 0..d1_c.len() {
        let fd1 = (c_p[idx] - c_m[idx]) / (2.0 * h_calm);
        let fd2_primal = (c_p[idx] - 2.0 * c_0[idx] + c_m[idx]) / (h_calm * h_calm);
        let fd2_d1 = (d1_cp[idx].d[0] - d1_cm[idx].d[0]) / (2.0 * h_d1);
        let g_tv = TapeScope::gradient_from(tv_c[idx]).gradient(v_th);
        assert!(
            (d1_c[idx].d[0] - fd1).abs() < 1e-4 * (1.0 + fd1.abs()),
            "calm out[{idx}] Dual mismatch: ad={}, fd={fd1}",
            d1_c[idx].d[0]
        );
        if fd1.abs() > 1e-6 {
            assert_eq!(
                d1_c[idx].d[0].signum(),
                fd1.signum(),
                "calm out[{idx}] Dual sign mismatch: ad={}, fd={fd1}",
                d1_c[idx].d[0]
            );
        }
        let d2_tol = if idx == 2 || idx == 4 { 1e-3 } else { 1e-4 };
        assert!(
            (d2_c[idx].d2[0][0] - fd2_d1).abs() < d2_tol * (1.0 + fd2_d1.abs()),
            "calm out[{idx}] Dual2 vs FD(d1) mismatch: ad={}, fd2_d1={fd2_d1}, fd2_primal={fd2_primal}",
            d2_c[idx].d2[0][0]
        );
        assert_eq!(
            d2_c[idx].d2[0][0].signum(),
            fd2_d1.signum(),
            "calm out[{idx}] Dual2 sign mismatch: ad={}, fd2_d1={fd2_d1}",
            d2_c[idx].d2[0][0]
        );
        assert!(
            (g_tv - d1_c[idx].d[0]).abs() < 1e-6 * (1.0 + d1_c[idx].d[0].abs()),
            "calm out[{idx}] TapeVar mismatch: tv={g_tv}, dual={}",
            d1_c[idx].d[0]
        );
    }

    // 2. Three-atom LognormalTransition bridge across v* = 0.006075694782.
    fn eval_three_atom_bridge<T: Real>(v: T) -> Vec<T> {
        let tau = T::from_f64(0.25);
        let neg_two_ln_099 = T::from_f64(-2.0 * 0.99_f64.ln());
        let r0 = tau * v * v / neg_two_ln_099;
        let r1 = T::one() - r0 * 2.0;
        let m = JointSpxVixMarginals::new(
            DiscreteMarginal {
                support: vec![T::from_f64(100.0)],
                probabilities: vec![T::one()],
            },
            DiscreteMarginal {
                support: vec![v],
                probabilities: vec![T::one()],
            },
            DiscreteMarginal {
                support: vec![T::from_f64(90.0), T::from_f64(100.0), T::from_f64(110.0)],
                probabilities: vec![r0, r1, r0],
            },
            tau,
        );
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m,
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: T::one(),
            max_iterations: 200,
            tolerance: 1e-12,
        })
        .expect("three-atom bridge must succeed");
        vec![
            rep.objective_value,
            rep.kl_divergence,
            rep.dual_hedge.dynamic_var_hedge[0],
        ]
    }

    let v_star = 0.006075694782_f64;
    let hv = 1e-7;
    let d1_v = eval_three_atom_bridge(Dual::<1>::variable(v_star, 0));
    let d2_v = eval_three_atom_bridge(Dual2::<1>::variable(v_star, 0));
    let v_p = eval_three_atom_bridge(v_star + hv);
    let v_0 = eval_three_atom_bridge(v_star);
    let v_m = eval_three_atom_bridge(v_star - hv);
    let d1_vp = eval_three_atom_bridge(Dual::<1>::variable(v_star + hv, 0));
    let d1_vm = eval_three_atom_bridge(Dual::<1>::variable(v_star - hv, 0));
    let _guard2 = TapeScope::guard_with_capacity(131_072);
    let vv = TapeScope::with_active(|t| t.input(v_star));
    let tv_v = eval_three_atom_bridge(vv);

    for idx in 0..d1_v.len() {
        let fd1 = (v_p[idx] - v_m[idx]) / (2.0 * hv);
        let fd2_p = (v_p[idx] - 2.0 * v_0[idx] + v_m[idx]) / (hv * hv);
        let fd2_d = (d1_vp[idx].d[0] - d1_vm[idx].d[0]) / (2.0 * hv);
        assert!(
            (d1_v[idx].d[0] - fd1).abs() < 1e-4 * (1.0 + fd1.abs()),
            "v* out[{idx}] Dual mismatch: ad={}, fd={fd1}",
            d1_v[idx].d[0]
        );
        assert!(
            (d2_v[idx].d2[0][0] - fd2_d).abs() < 1e-4 * (1.0 + fd2_d.abs()),
            "v* out[{idx}] Dual2 mismatch: ad={}, fd2_d={fd2_d}, fd2_p={fd2_p}",
            d2_v[idx].d2[0][0]
        );
        let g_tv = TapeScope::gradient_from(tv_v[idx]).gradient(vv);
        assert!(
            (g_tv - d1_v[idx].d[0]).abs() < 1e-8 * (1.0 + d1_v[idx].d[0].abs()),
            "v* out[{idx}] TapeVar mismatch: tv={g_tv}, dual={}",
            d1_v[idx].d[0]
        );
        assert!(
            (d1_vp[idx].d[0] - d1_vm[idx].d[0]).abs() < 1e-2 * (1.0 + d1_v[idx].d[0].abs()),
            "v* out[{idx}] derivative jump across v*: plus={}, minus={}",
            d1_vp[idx].d[0],
            d1_vm[idx].d[0]
        );
    }

    // 3. Primal continuity across v_0 = 2.0e-7 (var = 1e-14).
    let eval_var_cross = |v_low: f64| -> f64 {
        let spec = TwoRegimeSpxVixSpec {
            forward_t1: 100.0,
            t1: 0.25,
            tau: 0.25,
            carry_factor: 1.0,
            spx_t1_vol: 0.20,
            n_spx_t1: 3,
            vix_levels: vec![v_low, 0.25],
            spot_vol_leverage: -0.9,
            n_spx_t2: 5,
            spx_t2_z_max: 4.5,
        };
        let (m, _) = build_two_regime_spx_vix_marginals(&spec).expect("var-cross marginals valid");
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m,
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: 1.0,
            max_iterations: 300,
            tolerance: 1e-12,
        })
        .expect("var-cross bridge must succeed");
        rep.objective_value
    };
    let obj_hi = eval_var_cross(2.001e-7);
    let obj_lo = eval_var_cross(1.999e-7);
    assert!(
        (obj_hi - obj_lo).abs() < 1e-4,
        "primal jump across var = 1e-14: obj(2.001e-7)={obj_hi}, obj(1.999e-7)={obj_lo}"
    );

    // 4. Smooth finite Dual/Dual2/TapeVar at v = 0.0 (Dirac Face1 limit with multi-atom S2 support).
    fn eval_zero_vix<T: Real>(v0: T) -> Vec<T> {
        let tau = T::from_f64(0.25);
        let neg_two_ln_099 = T::from_f64(-2.0 * 0.99_f64.ln());
        let r_high_tail = tau * T::from_f64(0.20 * 0.20) / neg_two_ln_099;
        let r0 = r_high_tail * 0.5;
        let r1 = T::one() - r0 * 2.0;
        let m = JointSpxVixMarginals::new(
            DiscreteMarginal {
                support: vec![T::from_f64(100.0)],
                probabilities: vec![T::one()],
            },
            DiscreteMarginal {
                support: vec![v0, T::from_f64(0.20)],
                probabilities: vec![T::from_f64(0.5), T::from_f64(0.5)],
            },
            DiscreteMarginal {
                support: vec![T::from_f64(90.0), T::from_f64(100.0), T::from_f64(110.0)],
                probabilities: vec![r0, r1, r0],
            },
            tau,
        );
        let rep = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m,
            prior: JointSpxVixPrior::LognormalTransition,
            epsilon: T::one(),
            max_iterations: 100,
            tolerance: 1e-12,
        })
        .expect("v = 0 multi-atom Face1+Interior bridge must succeed");
        vec![rep.objective_value, rep.kl_divergence]
    }
    let z_d1 = eval_zero_vix(Dual::<1>::variable(0.0, 0));
    let z_d2 = eval_zero_vix(Dual2::<1>::variable(0.0, 0));
    for idx in 0..z_d1.len() {
        assert!(z_d1[idx].val.is_finite() && z_d1[idx].d[0].is_finite());
        assert!(
            z_d2[idx].val.is_finite()
                && z_d2[idx].d1[0].is_finite()
                && z_d2[idx].d2[0][0].is_finite()
        );
    }
    let _guard3 = TapeScope::guard_with_capacity(65_536);
    let vz = TapeScope::with_active(|t| t.input(0.0));
    let z_tv = eval_zero_vix(vz);
    for z in z_tv {
        assert!(TapeScope::gradient_from(z).gradient(vz).is_finite());
    }
}

#[test]
fn ift_svd_alignment_close_vix_and_near_tight_hall_cut_ad_parity() {
    // 1. Close-VIX benchmark V = [0.001, 0.002] with replicable tilt g_theta = theta * (S1 - 100) * V.
    let tau_cv = 30.0 / 365.0;
    let s2_left = [75.0, 85.0, 90.0, 100.0];
    let s2_right = [100.0, 110.0, 115.0, 125.0];
    let s2_all = vec![75.0, 85.0, 90.0, 100.0, 110.0, 115.0, 125.0];
    let (v0, v1) = (0.001_f64, 0.002_f64);
    let wl0 = solve_interior_w_on(&s2_left, 90.0, v0 * v0, tau_cv);
    let wl1 = solve_interior_w_on(&s2_left, 90.0, v1 * v1, tau_cv);
    let wr0 = solve_interior_w_on(&s2_right, 110.0, v0 * v0, tau_cv);
    let wr1 = solve_interior_w_on(&s2_right, 110.0, v1 * v1, tau_cv);
    let (p00, p01, p10, p11) = (0.35, 0.15, 0.15, 0.35);
    let mut r_cv = vec![0.0; 7];
    for k in 0..4 {
        r_cv[k] += p00 * wl0[k] + p01 * wl1[k];
        r_cv[k + 3] += p10 * wr0[k] + p11 * wr1[k];
    }
    let m_cv = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![90.0, 110.0],
            probabilities: vec![p00 + p01, p10 + p11],
        },
        DiscreteMarginal {
            support: vec![v0, v1],
            probabilities: vec![p00 + p10, p01 + p11],
        },
        DiscreteMarginal {
            support: s2_all,
            probabilities: r_cv,
        },
        tau_cv,
    );

    fn eval_close_vix_tilt<T: Real>(
        base: &JointSpxVixMarginals<f64>,
        theta: T,
    ) -> (T, T, T, Vec<T>) {
        let m = lift_marginals::<T>(base);
        let rep = solve_joint_spx_vix_schrodinger_bridge_with_payoff(
            &JointSpxVixBridgeSpec {
                marginals: m.clone(),
                prior: JointSpxVixPrior::Product,
                epsilon: T::one(),
                max_iterations: 300,
                tolerance: 1e-12,
            },
            |s1, v, _s2| theta * (s1 - T::from_f64(100.0)) * v,
        )
        .expect("close-VIX tilted bridge must converge");
        let corr = rep.spx_vix_correlation(&m);
        (
            rep.dual_hedge.static_spx_t2[5],
            corr,
            rep.objective_value,
            rep.coupling,
        )
    }

    let exact_du2_5 =
        (20.0 / (v0 + v1)) * (-(2.0 / tau_cv)) * (1.15_f64.ln() - 0.6 * 1.25_f64.ln());
    let (u2_5_d1, corr_d1, obj_d1, coup_d1) =
        eval_close_vix_tilt(&m_cv, Dual::<1>::variable(0.0, 0));
    let (u2_5_d2, corr_d2, obj_d2, _) = eval_close_vix_tilt(&m_cv, Dual2::<1>::variable(0.0, 0));
    let _guard_cv = TapeScope::guard_with_capacity(262_144);
    let vt_cv = TapeScope::with_active(|t| t.input(0.0));
    let (u2_5_tv, corr_tv, _obj_tv, _) = eval_close_vix_tilt(&m_cv, vt_cv);
    let g_u2_5_tv = TapeScope::gradient_from(u2_5_tv).gradient(vt_cv);
    let g_corr_tv = TapeScope::gradient_from(corr_tv).gradient(vt_cv);

    assert!(
        (u2_5_d1.d[0] - exact_du2_5).abs() < 1e-4 * exact_du2_5.abs(),
        "close-VIX Dual d(u2[5])/dtheta={}, exact={exact_du2_5}",
        u2_5_d1.d[0]
    );
    assert!(
        (g_u2_5_tv - exact_du2_5).abs() < 1e-4 * exact_du2_5.abs(),
        "close-VIX TapeVar d(u2[5])/dtheta={g_u2_5_tv}, exact={exact_du2_5}"
    );
    assert!(
        corr_d1.d[0].abs() < 1e-7,
        "close-VIX Dual d(corr)/dtheta={} (expected 0)",
        corr_d1.d[0]
    );
    assert!(
        g_corr_tv.abs() < 1e-7,
        "close-VIX TapeVar d(corr)/dtheta={g_corr_tv} (expected 0)"
    );
    assert!(
        obj_d2.d2[0][0].abs() < 1e-5,
        "close-VIX Dual2 d2(obj)/dtheta2={} (expected 0), d1={}, corr_d2={}, u2_5_d2={}",
        obj_d2.d2[0][0],
        obj_d1.d[0],
        corr_d2.d2[0][0],
        u2_5_d2.d2[0][0]
    );
    // Verify coupling tangents preserve all SPX(T2) marginals identically.
    for k in 0..7 {
        let mut dk = 0.0;
        for i in 0..2 {
            for j in 0..2 {
                dk += coup_d1[(i * 2 + j) * 7 + k].d[0];
            }
        }
        assert!(
            dk.abs() < 1e-7,
            "close-VIX coupling tangent violates S2 marginal conservation at k={k}: {dk}"
        );
    }

    // 2. Near-tight Hall cuts on the irreducible grid:
    //    - gap = 1e-5, 1e-9, 1e-12 (unpruned): exact analytical limit d(u1[1])/dK = -0.51531698...
    //    - gap = 5e-14 (pruned below 1e-12 * cap): matches central FD to < 1e-6.
    let tau_h = 0.25;
    let s2_irr = [80.0, 90.0, 100.0, 110.0, 120.0];
    let w_85_20 = solve_interior_w_on(&s2_irr, 85.0, 0.20 * 0.20, tau_h);
    let w_100_20 = solve_interior_w_on(&s2_irr, 100.0, 0.20 * 0.20, tau_h);
    let w_100_35 = solve_interior_w_on(&s2_irr, 100.0, 0.35 * 0.35, tau_h);

    let eval_hall_gap = |gap: f64| -> JointSpxVixMarginals<f64> {
        let r_gap: Vec<f64> = (0..5)
            .map(|k| (0.65 - gap) * w_85_20[k] + gap * w_100_20[k] + 0.35 * w_100_35[k])
            .collect();
        JointSpxVixMarginals::new(
            DiscreteMarginal {
                support: vec![85.0, 100.0],
                probabilities: vec![0.65 - gap, 0.35 + gap],
            },
            DiscreteMarginal {
                support: vec![0.20, 0.35],
                probabilities: vec![0.65, 0.35],
            },
            DiscreteMarginal {
                support: s2_irr.to_vec(),
                probabilities: r_gap,
            },
            tau_h,
        )
    };
    fn eval_hall_bounds<T: Real>(base: &JointSpxVixMarginals<f64>, k: T) -> (T, T) {
        let m = lift_marginals::<T>(base);
        let rep = solve_joint_spx_vix_mot_bounds(
            &JointSpxVixMotBoundsSpec {
                marginals: m,
                prior: JointSpxVixPrior::Product,
                epsilon: T::from_f64(0.05),
                max_iterations: 250,
                tolerance: 1e-12,
                certify_lp: false,
            },
            &JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: k },
        )
        .expect("near-tight Hall bounds must converge");
        (
            rep.lower_hedge.static_spx_t1[1],
            rep.entropic_lower_objective,
        )
    }

    let k0 = 1.01_f64;
    let (u1_ref_d1, _) = eval_hall_bounds(&eval_hall_gap(1e-9), Dual::<1>::variable(k0, 0));
    let (u1_ref_d2, _) = eval_hall_bounds(&eval_hall_gap(1e-9), Dual2::<1>::variable(k0, 0));
    let exact_du1_dk = u1_ref_d1.d[0];
    let exact_d2u1_dk2 = u1_ref_d2.d2[0][0];
    assert!((exact_du1_dk - (-0.51531698)).abs() < 1e-6);

    for &gap in &[
        1e-5_f64, 1e-9_f64, 1e-12_f64, 4e-13_f64, 3e-13_f64, 5e-14_f64,
    ] {
        let m_gap = eval_hall_gap(gap);
        let hk = 1e-5;
        let (u1_d1, obj_d1) = eval_hall_bounds(&m_gap, Dual::<1>::variable(k0, 0));
        let (u1_d2, obj_d2) = eval_hall_bounds(&m_gap, Dual2::<1>::variable(k0, 0));
        let (u1_p, obj_p) = eval_hall_bounds(&m_gap, k0 + hk);
        let (u1_m, obj_m) = eval_hall_bounds(&m_gap, k0 - hk);
        let (u1_d1p, obj_d1p) = eval_hall_bounds(&m_gap, Dual::<1>::variable(k0 + 1e-6, 0));
        let (u1_d1m, obj_d1m) = eval_hall_bounds(&m_gap, Dual::<1>::variable(k0 - 1e-6, 0));
        let _guard_h = TapeScope::guard_with_capacity(262_144);
        let vk_h = TapeScope::with_active(|t| t.input(k0));
        let (u1_tv, obj_tv) = eval_hall_bounds(&m_gap, vk_h);
        let g_u1_tv = TapeScope::gradient_from(u1_tv).gradient(vk_h);
        let g_obj_tv = TapeScope::gradient_from(obj_tv).gradient(vk_h);

        let fd_obj = (obj_p - obj_m) / (2.0 * hk);
        let fd2_obj = (obj_d1p.d[0] - obj_d1m.d[0]) / 2e-6;
        assert!(
            (obj_d1.d[0] - fd_obj).abs() < 1e-6 * (1.0 + fd_obj.abs()),
            "gap={gap} Dual d(obj)/dK mismatch: ad={}, fd={fd_obj}",
            obj_d1.d[0]
        );
        assert!(
            (g_obj_tv - obj_d1.d[0]).abs() < 1e-8 * (1.0 + obj_d1.d[0].abs()),
            "gap={gap} TapeVar d(obj)/dK mismatch: tv={g_obj_tv}, dual={}",
            obj_d1.d[0]
        );
        assert!(
            (obj_d2.d2[0][0] - fd2_obj).abs() < 1e-5 * (1.0 + fd2_obj.abs()),
            "gap={gap} Dual2 d2(obj)/dK2 mismatch: ad={}, fd2={fd2_obj}",
            obj_d2.d2[0][0]
        );

        if gap <= 3.5e-13 {
            // Pruned below 1e-12 * cap: well-conditioned disconnected graph matches central FD tightly.
            let fd_u1 = (u1_p - u1_m) / (2.0 * hk);
            let fd2_u1 = (u1_d1p.d[0] - u1_d1m.d[0]) / 2e-6;
            assert!(
                (u1_d1.d[0] - fd_u1).abs() < 1e-6 * (1.0 + fd_u1.abs()),
                "gap={gap} pruned Dual d(u1[1])/dK mismatch: ad={}, fd={fd_u1}",
                u1_d1.d[0]
            );
            assert!(
                (g_u1_tv - fd_u1).abs() < 1e-6 * (1.0 + fd_u1.abs()),
                "gap={gap} pruned TapeVar d(u1[1])/dK mismatch: tv={g_u1_tv}, fd={fd_u1}"
            );
            assert!(
                (u1_d2.d2[0][0] - fd2_u1).abs() < 1e-5 * (1.0 + fd2_u1.abs()),
                "gap={gap} pruned Dual2 d2(u1[1])/dK2 mismatch: ad={}, fd2={fd2_u1}",
                u1_d2.d2[0][0]
            );
        } else {
            // Unpruned near-tight Hall cut: matches exact analytical limit (-0.51531698...).
            let d1_tol = if gap <= 1e-12 { 5e-4 } else { 1e-5 };
            assert!(
                (u1_d1.d[0] - exact_du1_dk).abs() < d1_tol * exact_du1_dk.abs(),
                "gap={gap} Dual d(u1[1])/dK mismatch: ad={}, exact={exact_du1_dk}",
                u1_d1.d[0]
            );
            assert!(
                (u1_d2.d1[0] - exact_du1_dk).abs() < d1_tol * exact_du1_dk.abs(),
                "gap={gap} Dual2.d1 d(u1[1])/dK mismatch: ad={}, exact={exact_du1_dk}",
                u1_d2.d1[0]
            );
            assert!(
                (g_u1_tv - exact_du1_dk).abs() < d1_tol * exact_du1_dk.abs(),
                "gap={gap} TapeVar d(u1[1])/dK mismatch: tv={g_u1_tv}, exact={exact_du1_dk}"
            );
            let d2_tol = if gap <= 1e-12 { 1e-1 } else { 1e-3 };
            assert!(
                (u1_d2.d2[0][0] - exact_d2u1_dk2).abs() < d2_tol * exact_d2u1_dk2.abs(),
                "gap={gap} Dual2 d2(u1[1])/dK2 mismatch: ad={}, exact={exact_d2u1_dk2}",
                u1_d2.d2[0][0]
            );
        }
    }
}
#[test]
fn joint_lp_digital_bounds_and_hedges_scale_with_cash() {
    let (m, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();
    for i in 0..m.spx_t1.support.len() {
        assert!(m.spx_t2.support.contains(&m.forward_spx_t1(i)));
    }
    // Independent HiGHS LP using the untransformed log-contract equations on all 108 triples.
    for cash in [1., 1e-12, 1e-100, 1e100] {
        let payoff = |s, v, y| if y > s && v > 0.20 { cash } else { 0. };
        let lp = certify_joint_spx_vix_mot_lp(&m, payoff).unwrap();
        assert!((lp.exact_lower_bound / cash - 0.126_002_503_821_686_3).abs() < 1e-10);
        assert!((lp.exact_upper_bound / cash - 0.306_874_813_255_142_7).abs() < 1e-10);
        assert!(lp.lower_duality_gap.max(lp.upper_duality_gap) < 1e-10 * cash);
        assert_all_triples_dominated(&m, &payoff, &lp, 1e-10 * cash);
    }
}

#[test]
fn generator_keeps_the_same_transitions_in_different_spx_units() {
    let mut spec = TwoRegimeSpxVixSpec {
        forward_t1: 1.,
        t1: 0.25,
        tau: 0.25,
        carry_factor: 1.04,
        spx_t1_vol: 0.2,
        n_spx_t1: 3,
        vix_levels: vec![0.1, 0.3],
        spot_vol_leverage: -0.8,
        n_spx_t2: 9,
        spx_t2_z_max: 3.2,
    };
    let (base, plan) = build_two_regime_spx_vix_marginals(&spec).unwrap();
    // Holding v²τ fixed must preserve each conditional transition.
    for (f, v) in [
        (1e-180, 1.),
        (1e-20, 1.),
        (1e180, 1.),
        (1., 1e-100),
        (1., 1e100),
    ] {
        spec.forward_t1 = f;
        spec.tau = 0.25 / v / v;
        spec.vix_levels = vec![0.1 * v, 0.3 * v];
        let (m, scaled) = build_two_regime_spx_vix_marginals(&spec).unwrap();
        for (&p, q) in plan.iter().zip(scaled) {
            assert!((p - q).abs() < 1e-12);
        }
        for (&x, y) in base.spx_t2.support.iter().zip(m.spx_t2.support) {
            assert!((y / f - x).abs() < 1e-12);
        }
    }
}

#[test]
fn joint_lp_payoffs_are_detached_on_success_and_failure() {
    let atom = |s| DiscreteMarginal {
        support: vec![s],
        probabilities: vec![1.],
    };
    let m = JointSpxVixMarginals::new(atom(1.), atom(0.), atom(1.), 1.);
    let _guard = TapeScope::guard_with_capacity(128);
    let x = TapeScope::with_active(|t| t.input(1.));
    let before = TapeScope::with_active(|t| t.ops.len());
    for c in [1., f64::NAN] {
        let lp = certify_joint_spx_vix_mot_lp(&m, |s, _, t| (x * (s + t)).val() * c);
        assert_eq!(lp.is_ok(), c.is_finite());
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    }
    assert_eq!(TapeScope::gradient_from(x * x).gradient(x), 2.);
}

#[test]
fn tight_essvi_smiles_must_still_satisfy_the_butterfly_cap() {
    let smile = |expiry, theta: f64| SpxSmileSpec::Essvi {
        expiry,
        theta,
        rho: 0.,
        psi: 4.5 * theta.sqrt(),
    };
    // At k = sqrt(theta), w/theta = (1 + sqrt(1 + 4.5²))/2.
    // This smile has a negative density between the sampled strikes.
    let q = 4.5_f64;
    let r = q.hypot(1.);
    let w = (1. + r) / 2.;
    let wp = q * q / (2. * r);
    let wpp = q * q / (2. * r.powi(3));
    assert!((1. - wp / (2. * w)).powi(2) - wp * wp / (4. * w) + wpp / 2. < 0.);
    let bad = discretize_parametric_spx_vix_marginals(
        1.,
        1.,
        0.25,
        smile(0.25, 1e-14),
        smile(0.5, 2e-14),
        0.4,
        3,
        2,
        9,
        3.,
    );
    assert!(matches!(bad, Err(JointSpxVixMotError::InvalidInput(_))));
}

#[test]
fn tight_smiles_recover_the_chord_premiums_and_forward_log_variance() {
    let vol = 1e-7;
    let smile = |expiry| SpxSmileSpec::FlatVol { expiry, vol };
    for f in [1., 100., 1e-180, 1e180, 1e-300, 1e300] {
        let m = discretize_parametric_spx_vix_marginals(
            f,
            1.,
            0.25,
            smile(0.25),
            smile(0.5),
            0.4,
            3,
            2,
            9,
            3.,
        )
        .unwrap();
        let last = &m.spx_t2;
        for &k in &last.support[1..last.support.len() - 1] {
            let call = k >= f;
            let sign = if call { 1. } else { -1. };
            let price = last
                .support
                .iter()
                .zip(&last.probabilities)
                .map(|(&s, &p)| p * (sign * (s - k)).max(0.))
                .sum::<f64>();
            let expected = ql_vol::black76_price(f, k, vol, 0.5, 1., call);
            assert!((price / expected - 1.).abs() < 1e-7);
        }
        // 80-digit Black truncated moments at z=±1.5, then exact chord
        // slopes on the seven interior knots, including the three barycenters.
        let ratio = m.log_contract_implied_vix_sq() / (vol * vol);
        assert!(
            (ratio - 1.759_378_606_333_989_5).abs() < 1e-7,
            "{f} {ratio}"
        );
    }
}

#[test]
fn joint_log_contract_small_moves_and_changes_of_units() {
    for (s, h) in [
        (64., 2_f64.powi(-25)),
        (1., 2_f64.powi(-20)),
        (1e-60, 0.25),
        (1e60, 0.25),
    ] {
        let v2 = -0.5 * (-h * h).ln_1p();
        let atom = |x| DiscreteMarginal {
            support: vec![x],
            probabilities: vec![1.],
        };
        let mut m = JointSpxVixMarginals::new(
            atom(s),
            atom(v2.sqrt()),
            DiscreteMarginal {
                support: vec![s * (1. - h), s, s * (1. + h)],
                probabilities: vec![0.25, 0.5, 0.25],
            },
            1.,
        );
        assert!((m.log_contract_implied_vix_sq() / v2 - 1.).abs() < 1e-12);
        let summary = m.validate().unwrap();
        assert_eq!(summary.interior_cells, 1);
        assert!((summary.log_contract_variance / v2 - 1.).abs() < 1e-12);
        let report = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: 1.,
            max_iterations: 100,
            tolerance: 1e-11,
        })
        .unwrap();
        for (k, &p) in m.spx_t2.probabilities.iter().enumerate() {
            assert!((report.prob(0, 0, k) - p).abs() < 1e-11);
        }
        let variance = report.conditional_vix_log_contract_var(&m, 0, 0).unwrap();
        assert!((variance / v2 - 1.).abs() < 1e-11);
        assert!(report.kl_divergence.abs() < 1e-12);
        let payoff = |_, _, y| f64::from(y > s);
        let lp = certify_joint_spx_vix_mot_lp(&m, payoff).unwrap();
        assert!((lp.exact_lower_bound - 0.25).abs() < 1e-12);
        assert!((lp.exact_upper_bound - 0.25).abs() < 1e-12);
        assert_all_triples_dominated(&m, &payoff, &lp, 1e-10);
        m.vix_t1 = atom(0.);
        assert_eq!(
            m.validate().unwrap_err(),
            JointSpxVixMotError::VixLogContractMismatch
        );
    }
}

#[test]
fn log_contract_derivatives_and_custom_prior_normalization() {
    let c = Dual2::<2>::from_value;
    let h = Dual2::<2>::variable(2_f64.powi(-25), 0);
    let s = c(64.);
    let v2 = (-h * h).ln_1p() * -0.5;
    let atom = |x| DiscreteMarginal {
        support: vec![x],
        probabilities: vec![c(1.)],
    };
    let m = JointSpxVixMarginals::new(
        atom(s),
        atom(v2.sqrt()),
        DiscreteMarginal {
            support: vec![s * (c(1.) - h), s, s * (c(1.) + h)],
            probabilities: vec![c(0.25), c(0.5), c(0.25)],
        },
        c(1.),
    );
    for scale in [1., 1e-200, 1e308] {
        let w = Dual2::<2>::variable(1., 1) * scale;
        let r = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m.clone(),
            prior: JointSpxVixPrior::Custom(vec![w; 3]),
            epsilon: c(1.),
            max_iterations: 100,
            tolerance: 1e-11,
        })
        .unwrap();
        for v in [
            m.log_contract_implied_vix_sq(),
            r.conditional_vix_log_contract_var(&m, 0, 0).unwrap(),
        ] {
            assert!(v.all_lanes_finite());
            assert!((v.d1[0] / v2.d1[0] - 1.).abs() < 1e-12);
            assert!((v.d2[0][0] / v2.d2[0][0] - 1.).abs() < 1e-12);
        }
        let kl = r.kl_divergence;
        assert!((kl.val - 0.5 * (9_f64 / 8.).ln()).abs() < 1e-12);
        assert!(kl.d1[1].abs() < 1e-12 && kl.d2[1][1].abs() < 1e-12);
    }
}

#[test]
fn joint_correlation_uses_dimensionless_centered_spreads() {
    let (m, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();
    let r = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.,
        max_iterations: 200,
        tolerance: 1e-11,
    })
    .unwrap();
    let rho = r.spx_vix_correlation(&m);
    assert!(rho < -0.05);
    for scale in [1e-200, 1e180] {
        let mut scaled = m.clone();
        for s in scaled
            .spx_t1
            .support
            .iter_mut()
            .chain(&mut scaled.spx_t2.support)
        {
            *s *= scale;
        }
        assert!((r.spx_vix_correlation(&scaled) - rho).abs() < 1e-12);
    }
    let huge = TwoRegimeSpxVixSpec {
        n_spx_t1: usize::MAX,
        n_spx_t2: usize::MAX,
        ..compact_two_regime_spec()
    };
    assert!(matches!(
        build_two_regime_spx_vix_marginals(&huge),
        Err(JointSpxVixMotError::InvalidInput(_))
    ));
}

#[test]
fn joint_sure_cash_does_not_change_the_extremal_laws() {
    let (m, _) = build_two_regime_spx_vix_marginals(&compact_two_regime_spec()).unwrap();
    let spec = JointSpxVixMotBoundsSpec {
        marginals: m.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 0.1,
        max_iterations: 200,
        tolerance: 1e-11,
        certify_lp: true,
    };
    let payoff = |s, v, y| f64::from(y > s && v > 0.20);
    let base = solve_joint_spx_vix_mot_bounds_with_payoff(&spec, payoff).unwrap();
    for cash in [1e12, -1e12] {
        let shifted = |s, v, y| cash + payoff(s, v, y);
        let r = solve_joint_spx_vix_mot_bounds_with_payoff(&spec, shifted).unwrap();
        let lp = r.lp_certification.unwrap();
        let reference = base.lp_certification.as_ref().unwrap();
        for (x, y) in [
            (lp.exact_lower_bound, reference.exact_lower_bound),
            (lp.exact_upper_bound, reference.exact_upper_bound),
            (r.lower_primal_expectation, base.lower_primal_expectation),
            (r.upper_primal_expectation, base.upper_primal_expectation),
            (r.entropic_lower_objective, base.entropic_lower_objective),
            (r.entropic_upper_objective, base.entropic_upper_objective),
        ] {
            assert!((x - cash - y).abs() < 2e-4);
        }
        assert_all_triples_dominated(&m, &shifted, &lp, 5e-4);
    }
}

#[test]
fn fixed_terminal_law_needs_no_dense_solve_and_rejects_infinite_hedge_weights() {
    let point = |x| DiscreteMarginal {
        support: vec![x],
        probabilities: vec![1.],
    };
    let n = 8192;
    let support: Vec<f64> = (0..n).map(|k| 0.5 + (k as f64 + 0.5) / n as f64).collect();
    let v2 = -2. * support.iter().map(|x| x.ln()).sum::<f64>() / n as f64;
    let m = JointSpxVixMarginals::new(
        point(1.),
        point(v2.sqrt()),
        DiscreteMarginal {
            support,
            probabilities: vec![1. / n as f64; n],
        },
        1.,
    );
    let price = certify_joint_spx_vix_mot_lp(&m, |_, _, x| (x - 1.).max(0.)).unwrap();
    assert_eq!(
        (price.exact_lower_bound, price.exact_upper_bound),
        (0.125, 0.125)
    );
    let bridge = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m,
        prior: JointSpxVixPrior::Product,
        epsilon: 1.,
        max_iterations: 2,
        tolerance: 1e-11,
    })
    .unwrap();
    assert_eq!((bridge.kl_divergence, bridge.outer_iterations), (0., 0));
    // The prices are finite. A unit digital at an adjacent strike
    // would require a call position larger than f64 can represent.
    let s = f64::MIN_POSITIVE;
    let v = (-0.5 * (-0.125_f64.powi(2)).ln_1p()).sqrt();
    let tiny = JointSpxVixMarginals::new(
        point(s),
        point(v),
        DiscreteMarginal {
            support: vec![0.875 * s, s, 1.125 * s],
            probabilities: vec![0.25, 0.5, 0.25],
        },
        1.,
    );
    assert!(matches!(
        certify_joint_spx_vix_mot_lp(&tiny, |_, _, y| f64::from(y > s)),
        Err(JointSpxVixMotError::Numerical(_))
    ));
}

#[test]
fn one_tick_return_and_variance_payoffs_use_the_original_spread() {
    let spot = 100_f64;
    let dx = spot.next_up() - spot;
    let h = dx / spot;
    let v = (-0.5 * (-h * h).ln_1p()).sqrt();
    let atom = |s| DiscreteMarginal {
        support: vec![s],
        probabilities: vec![1.],
    };
    let m = JointSpxVixMarginals::new(
        atom(spot),
        atom(v),
        DiscreteMarginal {
            support: vec![spot - dx, spot, spot + dx],
            probabilities: vec![0.25, 0.5, 0.25],
        },
        1.,
    );
    let r = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
        marginals: m.clone(),
        prior: JointSpxVixPrior::Product,
        epsilon: 1.,
        max_iterations: 20,
        tolerance: 1e-12,
    })
    .unwrap();
    for (payoff, expected) in [
        (
            JointSpxVixPayoff::ForwardStartSpxCall { rel_strike: 1. },
            h * 0.25,
        ),
        (
            JointSpxVixPayoff::VixLeveragedSpxPayoff {
                rel_strike: 1.,
                is_call: false,
            },
            h * v * 0.25,
        ),
        (
            JointSpxVixPayoff::MidCurveVixSpxSpread {
                vix_weight: 0.,
                spx_weight: 1.,
                strike: 0.,
            },
            h * 0.25,
        ),
        (
            JointSpxVixPayoff::ConditionalVarianceCall {
                spx_threshold: None,
                var_strike: 0.,
            },
            0.5 * h * h,
        ),
    ] {
        let value = r.price_builtin_payoff(&m, &payoff);
        assert!(
            (value / expected - 1.).abs() < 1e-14,
            "{payoff:?} {value} vs {expected}"
        );
    }
}

#[test]
fn separate_spot_clusters_keep_their_own_log_returns_and_shared_risk() {
    fn law<T: Real>(h: T, carry: T, upper: f64) -> JointSpxVixMarginals<T> {
        let c = T::from_f64;
        let s1 = [c(1.), c(upper)];
        let s2 = s1
            .into_iter()
            .flat_map(|x| [x * carry * (c(1.) - h), x * carry * (c(1.) + h)])
            .collect();
        JointSpxVixMarginals::new(
            DiscreteMarginal {
                support: s1.to_vec(),
                probabilities: vec![c(0.25), c(0.75)],
            },
            DiscreteMarginal {
                support: vec![(-(-h * h).ln_1p()).sqrt()],
                probabilities: vec![c(1.)],
            },
            DiscreteMarginal {
                support: s2,
                probabilities: vec![c(0.125), c(0.125), c(0.375), c(0.375)],
            },
            c(1.),
        )
        .with_carry_factor(carry)
    }

    // Within each initial state the two returns are ±h with equal mass.
    let h = 2_f64.powi(-30);
    let variance = -(-h * h).ln_1p();
    for upper in [2., 1. + 2_f64.powi(-12)] {
        let mut m = law(h, 1., upper);
        assert!((m.log_contract_implied_vix_sq() / variance - 1.).abs() < 1e-13);
        let report = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: 1.,
            max_iterations: 100,
            tolerance: 1e-12,
        })
        .unwrap();
        for i in [0, 1] {
            let var = report.conditional_vix_log_contract_var(&m, i, 0).unwrap();
            assert!((var / variance - 1.).abs() < 1e-12);
        }
        let v = law(Dual2::<2>::variable(h, 0), Dual2::variable(1., 1), upper)
            .log_contract_implied_vix_sq();
        assert!((v.d1[0] / (2. * h / (1. - h * h)) - 1.).abs() < 1e-13);
        assert!((v.d2[0][0] - 2. * (1. + h * h) / (1. - h * h).powi(2)).abs() < 1e-13);
        assert!(v.d1[1].abs() < 1e-15 && v.d2[0][1].abs() < 1e-15);

        m.spx_t2.support[3] += 1e-6;
        assert_eq!(
            m.validate(),
            Err(JointSpxVixMotError::MartingaleMeanViolation)
        );
    }
}

#[test]
fn asymmetric_one_tick_dispersion_has_matching_primal_and_dual_checks() {
    for (s, n) in [(100_f64, 1.), (42., 128.), (1e-250, 4096.), (1e270, 1.)] {
        let h = (s.next_up() - s) * n;
        let x = h / s;
        // E[log(S2/S1)] = log((1−3x)(1+x)^3)/4.
        let v2 = -0.5 * (-x * x * (6. + x * (8. + 3. * x))).ln_1p();
        let atom = |s| DiscreteMarginal {
            support: vec![s],
            probabilities: vec![1.],
        };
        let m = JointSpxVixMarginals::new(
            atom(s),
            atom(v2.sqrt()),
            DiscreteMarginal {
                support: vec![s - 3. * h, s + h],
                probabilities: vec![0.25, 0.75],
            },
            1.,
        );
        assert!((m.log_contract_implied_vix_sq() / v2 - 1.).abs() < 1e-12);
        let report = solve_joint_spx_vix_schrodinger_bridge(&JointSpxVixBridgeSpec {
            marginals: m.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: 1.,
            max_iterations: 100,
            tolerance: 1e-12,
        })
        .unwrap();
        assert!(
            (report.conditional_vix_log_contract_var(&m, 0, 0).unwrap() / v2 - 1.).abs() < 1e-12
        );
        let lp = certify_joint_spx_vix_mot_lp(&m, |_, _, z| f64::from(z > s)).unwrap();
        assert!((lp.exact_lower_bound - 0.75).abs() < 1e-13);
        assert!((lp.exact_upper_bound - 0.75).abs() < 1e-13);
        assert!(lp.max_vix_dispersion_error / v2 < 1e-12);
    }
}
#[test]
fn signed_terminal_portfolio_keeps_cash_and_rejects_lost_nodal_replication() {
    let h = 0.25_f64;
    let atom = |s| DiscreteMarginal {
        support: vec![s],
        probabilities: vec![1.],
    };
    let m = JointSpxVixMarginals::new(
        atom(1.),
        atom((-0.5 * (-h * h).ln_1p()).sqrt()),
        DiscreteMarginal {
            support: vec![1. - h, 1., 1. + h],
            probabilities: vec![0.25, 0.5, 0.25],
        },
        1.,
    );
    let payoff = |_: f64, _: f64, y: f64| {
        if y < 1. {
            4e20
        } else if y > 1. {
            -4e20
        } else {
            2.
        }
    };
    let bridge = solve_joint_spx_vix_schrodinger_bridge_with_payoff(
        &JointSpxVixBridgeSpec {
            marginals: m.clone(),
            prior: JointSpxVixPrior::Product,
            epsilon: 1.,
            max_iterations: 20,
            tolerance: 1e-10,
        },
        payoff,
    )
    .unwrap();
    // The wings cancel. The central 2 carries probability 1/2.
    assert_eq!(bridge.price_payoff(&m, payoff), 1.);
    assert_eq!(bridge.payoff_expectation, 1.);
    assert_eq!(bridge.objective_value, 1.);
    assert_eq!(bridge.dual_hedge.static_cost(&m), 1.);
    // The slope (2−4e20)/0.25 loses the entire central cashflow in f64.
    assert!(matches!(
        certify_joint_spx_vix_mot_lp(&m, payoff),
        Err(JointSpxVixMotError::Numerical(_))
    ));
}

#[test]
fn physical_hedge_cancellation_cannot_hide_a_pointwise_violation() {
    let s = 1. + 2_f64.powi(-8);
    let h = 2_f64.powi(-30);
    let m = JointSpxVixMarginals::new(
        DiscreteMarginal {
            support: vec![1., s],
            probabilities: vec![0.25, 0.75],
        },
        DiscreteMarginal {
            support: vec![h],
            probabilities: vec![1.],
        },
        DiscreteMarginal {
            support: vec![1. - h, 1. + h, s * (1. - h), s * (1. + h)],
            probabilities: vec![0.125, 0.125, 0.375, 0.375],
        },
        1.,
    );
    let digital = |x: f64, _: f64, y: f64| f64::from(y > x);
    let lp = certify_joint_spx_vix_mot_lp(&m, digital).unwrap();
    assert!(
        (lp.exact_lower_bound - 0.5).abs() < 1e-12 && (lp.exact_upper_bound - 0.5).abs() < 1e-12
    );
    assert_all_triples_dominated(&m, &digital, &lp, 1e-9);
    // Reprice a separately rounded delta pair at the lowest up-cluster
    // knot. 92-digit log-contract evaluation puts the hedge above one.
    let mut rounded = lp.lower_hedge;
    rounded.static_spx_t1[0] = 0.;
    rounded.static_vix_t1[0] = 0.5;
    rounded.static_spx_t2[2] = 0.;
    rounded.dynamic_spx_delta[0] = -275056631467.4481;
    rounded.dynamic_var_hedge[0] = -137796751189.72406;
    assert!((rounded.evaluate_triple(&m, 0, 0, 2) - 1.000000034911097).abs() < 2e-15);
}
