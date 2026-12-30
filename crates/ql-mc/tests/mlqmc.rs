#![feature(portable_simd)]

use nalgebra::DMatrix;
use ql_ad::{Dual, Dual2, F64x8, Real, SimdTapeScope, TapeScope, TapeVar};
use ql_instruments::{
    SingleBarrierOptionSpec, TwoAssetExchangeRainbowOptionSpec,
    evaluate_margrabe_exchange_and_stulz_min_max_rainbow_option,
    evaluate_rubinstein_reiner_barrier_option_and_hitting_probability,
};
use ql_math::{MvnQmcConfig, PhiloxRng, mvn_rectangle_cdf};
use ql_mc::{
    GbmLocalVolMlqmcSpec, HestonIntegratedVarRule, HestonMlqmcPayoff, HestonMlqmcSpec,
    HierarchicalSobolTree, MAX_SOBOL_DIMENSION, MLQMC_MAX_LEVEL_CAP, MLQMC_MAX_REPLICATES,
    MlmcConfig, MlqmcConfig, MlqmcError, MlqmcFixedAllocation, MlqmcGbmScheme, MlqmcLevelEvaluator,
    MlqmcLocalVol, MlqmcPayoff, MlqmcScrambleMode, SobolFamily, TwoAssetBarrierPayoff,
    adaptive_mlmc_with_cost, adaptive_mlqmc_with_cost, derive_mlqmc_scramble_seed,
    estimate_rqmc_variance_rate, try_estimate_gbm_mlqmc_rates, try_estimate_gbm_rqmc_variance_rate,
    try_evaluate_smooth_qe_step_real, try_price_and_greeks_gbm_mlqmc_simd_aad,
    try_price_and_greeks_heston_mlqmc_simd_aad, try_price_gbm_mlqmc, try_price_gbm_mlqmc_real,
    try_price_heston_mlqmc, try_price_heston_mlqmc_real,
};
use ql_models::{HestonParams, heston_cos_price};

// ---------------------------------------------------------------------------
// Analytical reference helpers (Heynen–Kat 1994 & Iyengar–Metzler 1985/2010)
// ---------------------------------------------------------------------------

fn bivariate_normal_cdf(a: f64, b: f64, rho: f64) -> f64 {
    let lo = [-20.0, -20.0];
    let hi = [a.clamp(-19.9, 19.9), b.clamp(-19.9, 19.9)];
    if hi[0] <= lo[0] || hi[1] <= lo[1] {
        return 0.0;
    }
    let mat = DMatrix::from_row_slice(2, 2, &[1.0, rho, rho, 1.0]);
    mvn_rectangle_cdf(&lo, &hi, &mat, &MvnQmcConfig::default()).expect("valid 2D MVN CDF")
}

/// Exact Heynen & Kat (1994) / Haug §4.17.3 closed-form price of a 2-asset
/// continuous outside barrier call: Asset 1 pays `(S_1(T) - K)^+` subject to
/// Asset 2 staying strictly above (`is_down = true`) or below (`is_down = false`)
/// continuous barrier `H`.
#[allow(clippy::too_many_arguments)]
fn heynen_kat_outside_barrier_call(
    s1: f64,
    s2: f64,
    k: f64,
    h: f64,
    r: f64,
    q1: f64,
    q2: f64,
    sig1: f64,
    sig2: f64,
    rho: f64,
    t: f64,
    is_down: bool,
) -> f64 {
    let b1 = r - q1;
    let b2 = r - q2;
    let mu1 = b1 - 0.5 * sig1 * sig1;
    let mu2 = b2 - 0.5 * sig2 * sig2;
    let st = t.sqrt();
    let d1 = ((s1 / k).ln() + (mu1 + sig1 * sig1) * t) / (sig1 * st);
    let d2 = d1 - sig1 * st;
    let d1_prime = d1 + (2.0 * rho * (h / s2).ln()) / (sig2 * st);
    let d2_prime = d2 + (2.0 * rho * (h / s2).ln()) / (sig2 * st);
    let e1 = ((h / s2).ln() - (mu2 + rho * sig1 * sig2) * t) / (sig2 * st);
    let e2 = e1 + (rho * sig1 * st);
    let e1_prime = e1 - (2.0 * (h / s2).ln()) / (sig2 * st);
    let e2_prime = e2 - (2.0 * (h / s2).ln()) / (sig2 * st);
    let eta: f64 = if is_down { -1.0 } else { 1.0 };

    let pow1 = (h / s2).powf(2.0 * (mu2 + rho * sig1 * sig2) / (sig2 * sig2));
    let pow2 = (h / s2).powf(2.0 * mu2 / (sig2 * sig2));

    let term1 = s1
        * (-q1 * t).exp()
        * (bivariate_normal_cdf(d1, eta * e1, -eta * rho)
            - pow1 * bivariate_normal_cdf(d1_prime, eta * e1_prime, -eta * rho));
    let term2 = k
        * (-r * t).exp()
        * (bivariate_normal_cdf(d2, eta * e2, -eta * rho)
            - pow2 * bivariate_normal_cdf(d2_prime, eta * e2_prime, -eta * rho));
    term1 - term2
}

fn ln_gamma_pos(z: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let zm1 = z - 1.0;
    let mut x = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        x += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Exact Iyengar (1985) / Metzler (2010) continuous 2D survival probability
/// `P(inf_{t in [0, T]} W_1(t) > log_b[0] and inf_{t in [0, T]} W_2(t) > log_b[1])`
/// for driftless correlated Brownian motions with variances `vars = [sig1^2 T, sig2^2 T]`
/// and correlation `rho` (where `log_b[i] < 0`).
fn exact_iyengar_metzler_2d_survival(log_b: [f64; 2], vars: [f64; 2], rho: f64) -> f64 {
    let h0 = -log_b[0] / vars[0].sqrt();
    let h1 = -log_b[1] / vars[1].sqrt();
    let sin_beta = (1.0 - rho * rho).sqrt();
    let beta = (-rho).acos();
    let ux = (h0 - rho * h1) / sin_beta;
    let uy = h1;
    let r0 = ux.hypot(uy);
    let theta0 = uy.atan2(ux);
    let w = 0.5 * r0 * r0;
    let ln_w = w.ln();
    let mut total = 0.0;
    for k in 0_u32..120 {
        let n = 2 * k + 1;
        let nf = f64::from(n);
        let nu = nf * std::f64::consts::PI / beta;
        let mut radial = 0.0;
        let mut term =
            (0.5 * nu * ln_w - w + ln_gamma_pos(0.5 * nu + 1.0) - ln_gamma_pos(nu + 1.0)).exp();
        for m in 0_u32..400 {
            radial += term;
            let mf = f64::from(m);
            let next = term * w * (0.5 * nu + mf + 1.0) / ((mf + 1.0) * (nu + mf + 1.0));
            if next <= 1e-16 * radial && mf > w {
                break;
            }
            term = next;
        }
        total += (4.0 / std::f64::consts::PI) * (nu * theta0).sin() / nf * radial;
        if radial < 1e-16 * total.abs() && k >= 4 {
            break;
        }
    }
    total.clamp(0.0, 1.0)
}

// ===========================================================================
// 1. Deterministic Prefix-Coordinate Telescoping & Exact Stratification
// ===========================================================================

#[test]
fn deterministic_prefix_coordinate_telescoping_and_net_stratification() {
    let maturity = 1.75;
    for mode in [
        MlqmcScrambleMode::OwenDigitalNet,
        MlqmcScrambleMode::QuantLibBurley,
    ] {
        for family in [SobolFamily::JoeKuoD6, SobolFamily::Kuo] {
            for base_steps in [1_usize, 3, 4] {
                for factors in [1_usize, 3] {
                    let seed = 42_u32;
                    for level in 1..=4 {
                        let mut coarse_tree = HierarchicalSobolTree::try_new(
                            base_steps,
                            level - 1,
                            factors,
                            maturity,
                            family,
                            1,
                            seed,
                            mode,
                        )
                        .unwrap();
                        let mut fine_tree = HierarchicalSobolTree::try_new(
                            base_steps, level, factors, maturity, family, 1, seed, mode,
                        )
                        .unwrap();

                        let c_steps = coarse_tree.fine_steps();
                        for ordinal in 0..16_u32 {
                            let c_inc = coarse_tree.sample_increments_at(ordinal).unwrap();
                            let f_inc = fine_tree.sample_increments_at(ordinal).unwrap();
                            let f_coarse = f_inc.coarse_dw.expect("level >= 1 has coarse_dw");
                            assert_eq!(f_coarse.len(), c_inc.fine_dw.len());

                            // 1. Level-l coarse Brownian path equals level-(l-1) fine path to < 1e-15.
                            let max_prefix_err = f_coarse
                                .iter()
                                .zip(c_inc.fine_dw.iter())
                                .map(|(a, b)| (a - b).abs())
                                .fold(0.0_f64, f64::max);
                            assert!(
                                max_prefix_err < 1e-15,
                                "prefix telescoping mismatch: {max_prefix_err:.3e} (mode={mode:?}, family={family:?}, m0={base_steps}, d={factors}, l={level})"
                            );

                            // 2. Pairwise sum of fine increments reconstructs coarse increments to < 1e-15.
                            for j in 0..c_steps {
                                for f in 0..factors {
                                    let pair_sum = f_inc.fine_dw[(2 * j) * factors + f]
                                        + f_inc.fine_dw[(2 * j + 1) * factors + f];
                                    let expected = f_coarse[j * factors + f];
                                    assert!(
                                        (pair_sum - expected).abs() < 1e-15,
                                        "dyadic midpoint sum error: {:.3e}",
                                        (pair_sum - expected).abs()
                                    );
                                }
                            }

                            // 3. Level-0 increments are also preserved identically.
                            for (a, b) in f_inc.level0_dw.iter().zip(c_inc.level0_dw.iter()) {
                                assert!((a - b).abs() < 1e-15);
                            }
                        }
                    }
                }
            }
        }
    }

    // Verify exact 1D (t, m, s)-net stratification for OwenDigitalNet across all 2^8 strata.
    let m = 8_u32;
    let n = 1_usize << m;
    let dim = 16;
    let tree = HierarchicalSobolTree::try_new(
        4,
        2,
        1,
        1.0,
        SobolFamily::JoeKuoD6,
        1,
        1337,
        MlqmcScrambleMode::OwenDigitalNet,
    )
    .unwrap();
    assert_eq!(tree.dimension(), dim);
    let mut occ = vec![vec![0_u16; n]; dim];
    let mut words = vec![0_u32; dim];
    for i in 0..(n as u32) {
        tree.stream().point_u32_at(i, &mut words).unwrap();
        for d in 0..dim {
            let stratum = (words[d] >> (32 - m)) as usize;
            occ[d][stratum] += 1;
        }
    }
    for (d, counts) in occ.iter().enumerate() {
        assert!(
            counts.iter().all(|&c| c == 1),
            "OwenDigitalNet coordinate {d} broke exact 1D dyadic stratification"
        );
    }
}

#[test]
fn multilevel_telescoping_expectation_identity_gbm_local_vol_and_heston() {
    // 1. Multi-asset correlated local-vol (ParametricSmile with basket coupling):
    //    verify E[P_0 + sum_{l=1}^L Delta P_l] == E[P_L] both via independent MLQMC vs direct RQMC.
    let spec = GbmLocalVolMlqmcSpec {
        spots: vec![100.0, 105.0],
        vols: vec![0.22, 0.28],
        dividends: vec![0.01, 0.02],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, 0.45, 0.45, 1.0],
        rate: 0.04,
        maturity: 1.0,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticMilstein,
        local_vol: MlqmcLocalVol::ParametricSmile {
            skew: -0.18,
            convexity: 0.08,
            basket_coupling: 0.12,
        },
        pre_integrate: true,
    };
    let payoff = MlqmcPayoff::BasketCall { strike: 100.0 };
    let cfg_tel = MlqmcConfig {
        replicates: 16,
        seed: 77,
        ..Default::default()
    };
    let rates = try_estimate_gbm_mlqmc_rates(&spec, &payoff, 3, 10, &cfg_tel).unwrap();
    let ml_val: f64 = rates.levels.iter().map(|l| l.mean).sum();
    let ml_se: f64 = rates
        .levels
        .iter()
        .map(|l| l.rqmc_variance)
        .sum::<f64>()
        .sqrt();

    // Direct single-level evaluation at finest grid M_3 = 2 * 2^3 = 16 steps.
    let mut direct_spec = spec.clone();
    direct_spec.base_steps = 16;
    let direct_cfg = MlqmcConfig {
        replicates: 16,
        seed: 999,
        ..Default::default()
    };
    let direct_rates =
        try_estimate_gbm_mlqmc_rates(&direct_spec, &payoff, 1, 10, &direct_cfg).unwrap();
    let direct_val = direct_rates.levels[0].mean;
    let direct_se = direct_rates.levels[0].standard_error;
    let combined_se = ml_se.hypot(direct_se);
    assert!(
        (ml_val - direct_val).abs() < 3.5 * combined_se,
        "local-vol telescoping mismatch: ml={ml_val:.6} (se={ml_se:.4e}) vs direct={direct_val:.6} (se={direct_se:.4e})"
    );
    assert!(
        rates.beta >= 1.6,
        "local-vol cross-coupled antithetic Milstein beta expected >= 1.6, got {:.3}",
        rates.beta
    );

    // 2. Smooth-C^2 Andersen-QE Heston (Feller-violating): E[P_0 + sum Delta P_l] == E[P_L]
    //    both statistically (independent scrambles across levels vs direct finest grid) and
    //    against exact Heston COS.
    let h_spec = HestonMlqmcSpec::new(100.0, 0.03, 0.0, 1.0, 0.04, 1.5, 0.04, 0.75, -0.7, 2);
    let h_payoff = HestonMlqmcPayoff::EuropeanCall { strike: 100.0 };
    let h_ml_rep = try_price_heston_mlqmc(
        &h_spec,
        &h_payoff,
        &MlqmcConfig {
            tolerance: 1e-2,
            max_level: 3,
            initial_max_level: 3,
            replicates: 16,
            initial_log2_points: 6,
            seed: 77,
            ..Default::default()
        },
    )
    .unwrap();
    let mut h_direct_spec = h_spec.clone();
    h_direct_spec.base_steps = 16;
    let alloc_direct = MlqmcFixedAllocation {
        log2_points_per_level: vec![10],
        replicates: 16,
        seed: 999,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let h_direct_rep =
        try_price_and_greeks_heston_mlqmc_simd_aad(&h_direct_spec, &h_payoff, &alloc_direct)
            .unwrap();
    let h_comb_se = h_ml_rep.standard_error.hypot(h_direct_rep.standard_error);
    assert!(
        (h_ml_rep.estimate - h_direct_rep.price).abs() < 4.0 * h_comb_se.max(5e-3),
        "Heston telescoping mismatch: ml={:.6} (se={:.4e}) vs direct={:.6} (se={:.4e})",
        h_ml_rep.estimate,
        h_ml_rep.standard_error,
        h_direct_rep.price,
        h_direct_rep.standard_error
    );
}

// ===========================================================================
// 2. RQMC Variance Decay Rate & Work Dominance over Standard MLMC
// ===========================================================================

struct PseudoRandomMcAsianEval {
    spot: f64,
    strike: f64,
    rate: f64,
    vol: f64,
    maturity: f64,
    base_steps: usize,
}

impl MlqmcLevelEvaluator for PseudoRandomMcAsianEval {
    fn eval_range(
        &mut self,
        level: usize,
        _replicate: usize,
        scramble_seed: u32,
        start_ordinal: u32,
        count: u32,
    ) -> Result<(f64, f64), MlqmcError> {
        let rng = PhiloxRng::new(u64::from(scramble_seed));
        let steps = self.base_steps << level;
        let dt = self.maturity / (steps as f64);
        let sqrt_dt = dt.sqrt();
        let drift = (self.rate - 0.5 * self.vol * self.vol) * dt;
        let df = (-self.rate * self.maturity).exp();
        let mut sum = 0.0;
        for i in 0..count {
            let path_id = u64::from(start_ordinal + i);
            let mut s = self.spot;
            let mut int = 0.5 * s * dt;
            for k in 0..steps {
                let z = rng.normal4(path_id, (k / 4) as u32)[k % 4];
                s *= (drift + self.vol * sqrt_dt * z).exp();
                let w = if k + 1 == steps { 0.5 * dt } else { dt };
                int += s * w;
            }
            sum += df * (int / self.maturity - self.strike).max(0.0);
        }
        Ok((sum, (count as f64) * (steps as f64)))
    }
}

#[test]
fn rqmc_variance_rate_exceeds_1_5_vs_mc_1_0_and_antithetic_local_vol_beta() {
    // 1. Level-0 and Level-1 coupled RQMC variance rate on pre-integrated Arithmetic Asian (m = 4..=10, R = 16).
    let asian_spec = GbmLocalVolMlqmcSpec::single_asset(
        1.0,
        0.2,
        0.0,
        0.05,
        1.0,
        4,
        MlqmcGbmScheme::AntitheticMilstein,
    );
    let asian_payoff = MlqmcPayoff::ArithmeticAsianCall { strike: 1.0 };
    let rqmc_cfg_l0 = MlqmcConfig {
        replicates: 16,
        seed: 11,
        ..Default::default()
    };
    let rqmc_rate_l0 =
        try_estimate_gbm_rqmc_variance_rate(&asian_spec, &asian_payoff, 0, 4, 10, &rqmc_cfg_l0)
            .unwrap();
    assert!(
        rqmc_rate_l0.variance_decay_rate >= 1.5,
        "level-0 RQMC variance rate too low: {:.3} (points: {:?})",
        rqmc_rate_l0.variance_decay_rate,
        rqmc_rate_l0.points
    );

    // 2. Level-1 coupled RQMC variance rate on smooth pre-integrated GBM European Milstein & Basket (m = 4..=10, R = 16).
    let rqmc_cfg_l1 = MlqmcConfig {
        replicates: 16,
        seed: 23,
        ..Default::default()
    };
    let euro_spec = GbmLocalVolMlqmcSpec::single_asset(
        1.0,
        0.2,
        0.0,
        0.05,
        1.0,
        2,
        MlqmcGbmScheme::AntitheticMilstein,
    );
    let rqmc_rate_l1 = try_estimate_gbm_rqmc_variance_rate(
        &euro_spec,
        &MlqmcPayoff::EuropeanCall { strike: 1.0 },
        1,
        4,
        10,
        &rqmc_cfg_l1,
    )
    .unwrap();
    assert!(
        rqmc_rate_l1.variance_decay_rate >= 1.5,
        "level-1 coupled RQMC variance rate too low: {:.3}",
        rqmc_rate_l1.variance_decay_rate
    );

    // 3. Pseudo-random MC baseline on the exact same Asian integrand (~1.0 slope).
    let mut mc_l0 = PseudoRandomMcAsianEval {
        spot: 1.0,
        strike: 1.0,
        rate: 0.05,
        vol: 0.2,
        maturity: 1.0,
        base_steps: 4,
    };
    let mc_rate = estimate_rqmc_variance_rate(0, 5, 11, 24, 37, &mut mc_l0).unwrap();
    assert!(
        (0.75..=1.25).contains(&mc_rate.variance_decay_rate),
        "MC variance rate expected ~1.0, got {:.3}",
        mc_rate.variance_decay_rate
    );
    assert!(
        rqmc_rate_l0.variance_decay_rate > mc_rate.variance_decay_rate + 0.5,
        "RQMC rate ({:.3}) should decisively exceed MC rate ({:.3})",
        rqmc_rate_l0.variance_decay_rate,
        mc_rate.variance_decay_rate
    );

    // 4. Giles–Szpruch antithetic Milstein on 2-asset cross-coupled local-vol
    //    (non-zero off-diagonal Lévy area): verify beta >= 1.6 and gamma ~ 1.0.
    let lv_spec = GbmLocalVolMlqmcSpec {
        spots: vec![1.0, 1.0],
        vols: vec![0.25, 0.30],
        dividends: vec![0.0, 0.01],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, 0.5, 0.5, 1.0],
        rate: 0.04,
        maturity: 1.0,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticMilstein,
        local_vol: MlqmcLocalVol::ParametricSmile {
            skew: -0.2,
            convexity: 0.1,
            basket_coupling: 0.2,
        },
        pre_integrate: true,
    };
    let cfg = MlqmcConfig {
        replicates: 12,
        seed: 55,
        ..Default::default()
    };
    let rates = try_estimate_gbm_mlqmc_rates(
        &lv_spec,
        &MlqmcPayoff::BasketCall { strike: 1.0 },
        4,
        7,
        &cfg,
    )
    .unwrap();
    assert!(
        rates.beta >= 1.6,
        "Giles–Szpruch antithetic Milstein beta expected >= 1.6, got {:.3}",
        rates.beta
    );
    assert!(
        (rates.gamma - 1.0).abs() < 0.05,
        "dyadic cost rate gamma expected ~1.0, got {:.3}",
        rates.gamma
    );
}

#[test]
fn mlqmc_total_work_dominates_mlmc_at_2e_minus_4_tolerance() {
    // Apples-to-apples unit-notional Arithmetic Asian Call (Giles–Waterhouse benchmark)
    // at target RMSE eps = 2e-4 with identical Milstein stepper and sample-steps work units.
    let tol = 2e-4;
    let base_steps = 4_usize;
    let (s0, k, r, vol, t) = (1.0_f64, 1.0_f64, 0.05_f64, 0.20_f64, 1.0_f64);
    let df = (-r * t).exp();

    let gbm_spec = GbmLocalVolMlqmcSpec {
        spots: vec![s0],
        vols: vec![vol],
        dividends: vec![0.0],
        weights: vec![1.0],
        corr: vec![1.0],
        rate: r,
        maturity: t,
        base_steps,
        scheme: MlqmcGbmScheme::AntitheticMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    let payoff = MlqmcPayoff::ArithmeticAsianCall { strike: k };

    let mlqmc_cfg = MlqmcConfig {
        tolerance: tol,
        max_level: 6,
        initial_max_level: 2,
        replicates: 16,
        initial_log2_points: 4,
        max_log2_points: 16,
        weak_order_alpha: Some(1.0),
        seed: 101,
        ..Default::default()
    };
    let mlqmc_rep = try_price_gbm_mlqmc(&gbm_spec, &payoff, &mlqmc_cfg).unwrap();
    assert!(
        mlqmc_rep.tolerance_met,
        "MLQMC failed to meet tol={tol}: se={:.3e}, bias={:.3e}",
        mlqmc_rep.standard_error, mlqmc_rep.estimated_bias
    );

    // Matching mlmc.rs adaptive_mlmc_with_cost using identical antithetic Milstein Asian & sample-steps cost.
    let milstein_step = |s: f64, dt: f64, dw: f64| -> f64 {
        (s * (1.0 + r * dt + vol * dw + 0.5 * vol * vol * (dw * dw - dt))).max(1e-12)
    };
    let mlmc_cfg = MlmcConfig {
        tolerance: tol,
        max_level: 6,
        min_samples: 64,
        seed: 101,
    };
    let mlmc_diag = adaptive_mlmc_with_cost(&mlmc_cfg, |level, seed| {
        let rng = PhiloxRng::new(seed);
        if level == 0 {
            let h = t / (base_steps as f64);
            let sh = h.sqrt();
            let mut s = s0;
            let mut int = 0.5 * s * h;
            for step in 0..base_steps {
                let z = rng.normal4(0, (step / 4) as u32)[step % 4];
                s = milstein_step(s, h, sh * z);
                int += s * if step + 1 == base_steps { 0.5 * h } else { h };
            }
            (df * (int / t - k).max(0.0), base_steps as f64)
        } else {
            let c_steps = base_steps << (level - 1);
            let hc = t / (c_steps as f64);
            let hf = 0.5 * hc;
            let shf = hf.sqrt();
            let (mut sf_p, mut sf_m, mut sc) = (s0, s0, s0);
            let (mut int_p, mut int_m, mut int_c) = (0.5 * s0 * hf, 0.5 * s0 * hf, 0.5 * s0 * hc);
            for step in 0..c_steps {
                let z4 = rng.normal4(0, step as u32);
                let dw1 = shf * z4[0];
                let dw2 = shf * z4[1];
                let is_last = step + 1 == c_steps;

                let s1_p = milstein_step(sf_p, hf, dw1);
                let s2_p = milstein_step(s1_p, hf, dw2);
                int_p += s1_p * hf + s2_p * if is_last { 0.5 * hf } else { hf };
                sf_p = s2_p;

                let s1_m = milstein_step(sf_m, hf, dw2);
                let s2_m = milstein_step(s1_m, hf, dw1);
                int_m += s1_m * hf + s2_m * if is_last { 0.5 * hf } else { hf };
                sf_m = s2_m;

                let sc_next = milstein_step(sc, hc, dw1 + dw2);
                int_c += sc_next * if is_last { 0.5 * hc } else { hc };
                sc = sc_next;
            }
            let pp = df * (int_p / t - k).max(0.0);
            let pm = df * (int_m / t - k).max(0.0);
            let pc = df * (int_c / t - k).max(0.0);
            (0.5 * (pp + pm) - pc, (5 * c_steps) as f64)
        }
    })
    .unwrap();
    assert!(mlmc_diag.tolerance_met);

    // Price agreement between MLQMC and MLMC within 4 * tolerance.
    assert!(
        (mlqmc_rep.estimate - mlmc_diag.report.estimate).abs() < 4.0 * tol,
        "MLQMC ({:.6}) vs MLMC ({:.6}) mismatch",
        mlqmc_rep.estimate,
        mlmc_diag.report.estimate
    );

    // Work dominance: MLQMC must require at least 5x fewer sample-steps than MLMC.
    let speedup = mlmc_diag.report.work / mlqmc_rep.total_work;
    assert!(
        speedup >= 5.0,
        "expected >= 5x sample-step work reduction over mlmc.rs at tol=2e-4, got {speedup:.2}x (mlmc={:.0}, mlqmc={:.0})",
        mlmc_diag.report.work,
        mlqmc_rep.total_work
    );

    // QuantLibBurley scramble mode also meets tolerance and dominates mlmc.rs.
    let ql_cfg = MlqmcConfig {
        scramble_mode: MlqmcScrambleMode::QuantLibBurley,
        ..mlqmc_cfg
    };
    let ql_rep = try_price_gbm_mlqmc(&gbm_spec, &payoff, &ql_cfg).unwrap();
    assert!(ql_rep.tolerance_met);
    assert!((ql_rep.estimate - mlmc_diag.report.estimate).abs() < 4.0 * tol);
    assert!(mlmc_diag.report.work / ql_rep.total_work >= 4.0);
}

// ===========================================================================
// 3. Analytical & Cross-Engine Pricing Parity
// ===========================================================================

#[test]
fn analytical_parity_margrabe_multi_asset_basket_and_worst_of_digital() {
    // 1. 2-Asset Correlated Margrabe Exchange Option vs exact analytical formula.
    let margrabe_spec = TwoAssetExchangeRainbowOptionSpec {
        asset_1_spot: 105.0,
        asset_2_spot: 100.0,
        exchange_quantity_1: 1.0,
        exchange_quantity_2: 1.05,
        asset_1_dividend_yield: 0.02,
        asset_2_dividend_yield: 0.03,
        asset_1_volatility: 0.25,
        asset_2_volatility: 0.30,
        correlation_rho: 0.55,
        expiry_time_years: 1.5,
    };
    let exact_margrabe =
        evaluate_margrabe_exchange_and_stulz_min_max_rainbow_option(&margrabe_spec)
            .unwrap()
            .margrabe_exchange_2_for_1_price;

    let gbm_margrabe = GbmLocalVolMlqmcSpec {
        spots: vec![margrabe_spec.asset_1_spot, margrabe_spec.asset_2_spot],
        vols: vec![
            margrabe_spec.asset_1_volatility,
            margrabe_spec.asset_2_volatility,
        ],
        dividends: vec![
            margrabe_spec.asset_1_dividend_yield,
            margrabe_spec.asset_2_dividend_yield,
        ],
        weights: vec![
            margrabe_spec.exchange_quantity_1,
            margrabe_spec.exchange_quantity_2,
        ],
        corr: vec![
            1.0,
            margrabe_spec.correlation_rho,
            margrabe_spec.correlation_rho,
            1.0,
        ],
        rate: 0.04,
        maturity: margrabe_spec.expiry_time_years,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    let cfg = MlqmcConfig {
        tolerance: 5e-3,
        max_level: 4,
        replicates: 16,
        initial_log2_points: 5,
        seed: 7,
        ..Default::default()
    };
    let mlqmc_margrabe =
        try_price_gbm_mlqmc(&gbm_margrabe, &MlqmcPayoff::MargrabeExchange, &cfg).unwrap();
    assert!(
        (mlqmc_margrabe.estimate - exact_margrabe).abs() < 2e-2,
        "Margrabe parity failed: mlqmc={:.6} vs exact={:.6} (se={:.3e})",
        mlqmc_margrabe.estimate,
        exact_margrabe,
        mlqmc_margrabe.standard_error
    );

    // 2. 3-Asset Correlated Worst-Of Digital Call vs exact 3D MVN rectangle CDF.
    let spots = vec![100.0, 98.0, 104.0];
    let vols = vec![0.20, 0.25, 0.22];
    let divs = vec![0.01, 0.02, 0.0];
    let strikes = vec![95.0, 96.0, 100.0];
    let rate = 0.04;
    let maturity = 1.0;
    let corr = vec![1.0, 0.5, -0.2, 0.5, 1.0, 0.3, -0.2, 0.3, 1.0];
    let d_lo: Vec<f64> = (0..3)
        .map(|i| {
            let mu = rate - divs[i] - 0.5 * vols[i] * vols[i];
            ((strikes[i] / spots[i]).ln() - mu * maturity) / (vols[i] * maturity.sqrt())
        })
        .collect();
    let corr_mat = DMatrix::from_row_slice(3, 3, &corr);
    let exact_worst_of_prob = mvn_rectangle_cdf(
        &d_lo,
        &[20.0, 20.0, 20.0],
        &corr_mat,
        &MvnQmcConfig::default(),
    )
    .unwrap();
    let exact_worst_of_digital = (-rate * maturity).exp() * 10.0 * exact_worst_of_prob;

    let basket3_spec = GbmLocalVolMlqmcSpec {
        spots,
        vols,
        dividends: divs,
        weights: vec![0.4, 0.35, 0.25],
        corr,
        rate,
        maturity,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    let wo_cfg = MlqmcConfig {
        tolerance: 3e-3,
        max_level: 4,
        replicates: 16,
        initial_log2_points: 6,
        seed: 19,
        ..Default::default()
    };
    let wo_rep = try_price_gbm_mlqmc(
        &basket3_spec,
        &MlqmcPayoff::WorstOfDigitalCall {
            strikes: strikes.clone(),
            payout: 10.0,
        },
        &wo_cfg,
    )
    .unwrap();
    assert!(
        (wo_rep.estimate - exact_worst_of_digital).abs() < 1.5e-2,
        "3D WorstOfDigital parity failed: mlqmc={:.6} vs exact={:.6} (se={:.3e})",
        wo_rep.estimate,
        exact_worst_of_digital,
        wo_rep.standard_error
    );

    // 3. Exact Put–Call parity on 3-asset Basket Call/Put and Basket Digital Call/Put
    //    using identical fixed allocation.
    let fixed = MlqmcFixedAllocation {
        log2_points_per_level: vec![6, 5],
        replicates: 8,
        seed: 31,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let k_b = 100.0;
    let b_call = try_price_gbm_mlqmc_real(
        &basket3_spec,
        &MlqmcPayoff::BasketCall { strike: k_b },
        &fixed,
    )
    .unwrap();
    let b_put = try_price_gbm_mlqmc_real(
        &basket3_spec,
        &MlqmcPayoff::BasketPut { strike: k_b },
        &fixed,
    )
    .unwrap();
    let fwd_pv: f64 = (0..3)
        .map(|i| {
            basket3_spec.weights[i]
                * basket3_spec.spots[i]
                * (-basket3_spec.dividends[i] * maturity).exp()
        })
        .sum();
    let parity_rhs = fwd_pv - k_b * (-rate * maturity).exp();
    assert!(
        ((b_call - b_put) - parity_rhs).abs() < 5e-2,
        "3-asset basket put-call parity residual: {:.4e}",
        ((b_call - b_put) - parity_rhs).abs()
    );

    let d_call = try_price_gbm_mlqmc_real(
        &basket3_spec,
        &MlqmcPayoff::BasketDigitalCall {
            strike: k_b,
            payout: 10.0,
        },
        &fixed,
    )
    .unwrap();
    let d_put = try_price_gbm_mlqmc_real(
        &basket3_spec,
        &MlqmcPayoff::BasketDigitalPut {
            strike: k_b,
            payout: 10.0,
        },
        &fixed,
    )
    .unwrap();
    assert!(
        ((d_call + d_put) - 10.0 * (-rate * maturity).exp()).abs() < 1e-12,
        "Basket digital call+put parity failed: {:.3e}",
        ((d_call + d_put) - 10.0 * (-rate * maturity).exp()).abs()
    );
}

#[test]
fn reiner_rubinstein_1d_and_two_asset_continuous_barrier_parity() {
    // 1. 1D Down-and-Out Call & Up-and-Out Put vs exact Reiner–Rubinstein analytical prices.
    let cases = [
        (100.0, 100.0, 85.0, true, true),    // Down-and-Out Call
        (100.0, 95.0, 120.0, true, false),   // Up-and-Out Call
        (100.0, 105.0, 85.0, false, true),   // Down-and-Out Put
        (100.0, 100.0, 118.0, false, false), // Up-and-Out Put
    ];
    let (r, q, vol, t) = (0.05, 0.01, 0.25, 1.0);
    for (idx, &(s0, k, barrier, is_call, is_down)) in cases.iter().enumerate() {
        let rr = evaluate_rubinstein_reiner_barrier_option_and_hitting_probability(
            &SingleBarrierOptionSpec {
                spot_price: s0,
                strike_price: k,
                barrier_level: barrier,
                expiry_time_years: t,
                risk_free_rate: r,
                dividend_or_borrow_yield: q,
                volatility: vol,
                cash_rebate_at_expiry: 0.0,
                is_call,
            },
        )
        .unwrap()
        .knock_out_option_price;

        let spec = GbmLocalVolMlqmcSpec::single_asset(
            s0,
            vol,
            q,
            r,
            t,
            8,
            MlqmcGbmScheme::AntitheticLogMilstein,
        );
        let payoff = match (is_call, is_down) {
            (true, true) => MlqmcPayoff::DownAndOutCall { strike: k, barrier },
            (true, false) => MlqmcPayoff::UpAndOutCall { strike: k, barrier },
            (false, true) => MlqmcPayoff::DownAndOutPut { strike: k, barrier },
            (false, false) => MlqmcPayoff::UpAndOutPut { strike: k, barrier },
        };
        let cfg = MlqmcConfig {
            tolerance: 1.5e-2,
            max_level: 4,
            replicates: 16,
            initial_log2_points: 6,
            seed: 200 + idx as u64,
            ..Default::default()
        };
        let rep = try_price_gbm_mlqmc(&spec, &payoff, &cfg).unwrap();
        assert!(
            (rep.estimate - rr).abs() < 6e-2,
            "1D Reiner–Rubinstein barrier case {idx} failed: mlqmc={:.6} vs exact={:.6} (se={:.3e})",
            rep.estimate,
            rr,
            rep.standard_error
        );
    }

    // 2. 2-Asset Correlated Continuous Outside Barrier Call vs exact Heynen–Kat (1994).
    for (idx, &(rho, barrier, is_down)) in [(-0.5, 85.0, true), (0.55, 120.0, false)]
        .iter()
        .enumerate()
    {
        let exact = heynen_kat_outside_barrier_call(
            100.0, 100.0, 100.0, barrier, 0.04, 0.01, 0.02, 0.22, 0.28, rho, 1.0, is_down,
        );
        let spec = GbmLocalVolMlqmcSpec {
            spots: vec![100.0, 100.0],
            vols: vec![0.22, 0.28],
            dividends: vec![0.01, 0.02],
            weights: vec![0.5, 0.5],
            corr: vec![1.0, rho, rho, 1.0],
            rate: 0.04,
            maturity: 1.0,
            base_steps: 8,
            scheme: MlqmcGbmScheme::AntitheticLogMilstein,
            local_vol: MlqmcLocalVol::Constant,
            pre_integrate: true,
        };
        let cfg = MlqmcConfig {
            tolerance: 2e-2,
            max_level: 4,
            replicates: 16,
            initial_log2_points: 6,
            seed: 300 + idx as u64,
            ..Default::default()
        };
        let rep = try_price_gbm_mlqmc(
            &spec,
            &MlqmcPayoff::OutsideBarrierCall {
                strike: 100.0,
                barrier,
                is_down,
            },
            &cfg,
        )
        .unwrap();
        assert!(
            (rep.estimate - exact).abs() < 8e-2,
            "2-asset Heynen–Kat outside barrier (rho={rho}) failed: mlqmc={:.6} vs exact={:.6} (se={:.3e})",
            rep.estimate,
            exact,
            rep.standard_error
        );
    }

    // 3. 2-Asset Correlated Dual-Name Continuous Knock-Out Survival vs exact Iyengar–Metzler (1985/2010).
    for (idx, &rho) in [0.45_f64, -0.45_f64].iter().enumerate() {
        let (sig1, sig2, t) = (0.30, 0.35, 1.0);
        let (b1, b2) = (80.0, 78.0);
        let exact_surv = exact_iyengar_metzler_2d_survival(
            [(b1 / 100.0_f64).ln(), (b2 / 100.0_f64).ln()],
            [sig1 * sig1 * t, sig2 * sig2 * t],
            rho,
        );
        // Set r = 0, q_i = -0.5 * sig_i^2 so log-spot drift r - q_i - 0.5*sig_i^2 == 0.
        let spec = GbmLocalVolMlqmcSpec {
            spots: vec![100.0, 100.0],
            vols: vec![sig1, sig2],
            dividends: vec![-0.5 * sig1 * sig1, -0.5 * sig2 * sig2],
            weights: vec![0.5, 0.5],
            corr: vec![1.0, rho, rho, 1.0],
            rate: 0.0,
            maturity: t,
            base_steps: 8,
            scheme: MlqmcGbmScheme::AntitheticLogMilstein,
            local_vol: MlqmcLocalVol::Constant,
            pre_integrate: true,
        };
        let cfg = MlqmcConfig {
            tolerance: 2e-3,
            max_level: 5,
            replicates: 16,
            initial_log2_points: 6,
            seed: 400 + idx as u64,
            ..Default::default()
        };
        let rep = try_price_gbm_mlqmc(
            &spec,
            &MlqmcPayoff::TwoAssetContinuousBarrier {
                barriers: [b1, b2],
                is_down: [true, true],
                payoff: TwoAssetBarrierPayoff::NoTouchDigital { payout: 1.0 },
            },
            &cfg,
        )
        .unwrap();
        assert!(
            (rep.estimate - exact_surv).abs() < 6e-3,
            "2-asset Iyengar–Metzler dual barrier (rho={rho}) failed: mlqmc={:.6} vs exact={:.6} (se={:.3e})",
            rep.estimate,
            exact_surv,
            rep.standard_error
        );
    }
}

#[test]
fn smooth_qe_blend_preserves_the_conditional_stock_martingale() {
    let v = 0.16_f64;
    // At v = theta, kappa = dt = 1 this gives psi = 1.5 and equal branch weights.
    let sigma = (3. * v / (1. - (-2.0_f64).exp())).sqrt();
    let split = ql_math::inv_norm_cdf_f64(0.2); // exponential branch atom
    for rule in [
        HestonIntegratedVarRule::ExactMeanSimpson,
        HestonIntegratedVarRule::Trapezoidal,
    ] {
        for rho in [-0.9, 0.7] {
            let step =
                |z| try_evaluate_smooth_qe_step_real(v, z, 1., 1., v, sigma, rho, rule).unwrap();
            assert!((step(0.).blend_weight - 0.5).abs() < 1e-14);
            let integrand = |z| step(z).excess_log_return.exp() * ql_math::norm_pdf(z);
            let integral =
                |a, b| ql_math::gauss_kronrod_integrate(integrand, a, b, 1e-12, 4096).unwrap();
            let factor = integral(-12., split) + integral(split, 16.);
            assert!(
                (factor - 1.).abs() < 2e-11,
                "{rule:?} rho={rho} factor={factor}"
            );

            let c = Dual2::<1>::from_value;
            let jet = try_evaluate_smooth_qe_step_real(
                c(v),
                c(0.35),
                c(1.),
                c(1.),
                c(v),
                Dual2::variable(sigma, 0),
                c(rho),
                rule,
            )
            .unwrap()
            .excess_log_return;
            let f = |sig| {
                try_evaluate_smooth_qe_step_real(v, 0.35, 1., 1., v, sig, rho, rule)
                    .unwrap()
                    .excess_log_return
            };
            let h = 1e-5;
            let (up, down) = (f(sigma + h), f(sigma - h));
            assert!((jet.d1[0] - (up - down) / (2. * h)).abs() < 1e-6);
            assert!((jet.d2[0][0] - (up + down - 2. * f(sigma)) / (h * h)).abs() < 1e-4);
        }
    }
}

fn single_step_allocation() -> MlqmcFixedAllocation {
    MlqmcFixedAllocation {
        log2_points_per_level: vec![4],
        replicates: 2,
        seed: 1,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    }
}

fn narrow_pair<T: Real>(spot: T, vol: T, rho: f64, rate: f64) -> GbmLocalVolMlqmcSpec<T> {
    let c = T::from_f64;
    GbmLocalVolMlqmcSpec {
        spots: vec![spot; 2],
        vols: vec![vol; 2],
        dividends: vec![c(0.); 2],
        weights: vec![c(0.5); 2],
        corr: vec![c(1.), c(rho), c(rho), c(1.)],
        rate: c(rate),
        maturity: c(1.),
        base_steps: 1,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    }
}

#[test]
fn narrow_preintegrated_basket_preserves_both_sides_and_joint_spot_risk() {
    let alloc = single_step_allocation();
    let c = Dual2::<1>::from_value;
    for (s, k, vol, rho, carry) in [
        (100., 100., 1e-18, 0., 0.),
        (1e6, 1e6, 1e-16, 0.5, 6e-17),
        (100., 100_f64.next_up(), 1e-15, -0.5, -1e-16),
    ] {
        let spec = narrow_pair(s, vol, rho, carry);
        let ad = narrow_pair(Dual2::variable(s, 0), c(vol), rho, carry);
        // Equal names leave the average normal entirely in the integrated
        // direction at first order. Its width is sigma sqrt((1+rho)/2).
        let width = vol * ((1. + rho) * 0.5).sqrt();
        let gap = carry + (s - k) / s;
        for sign in [1., -1.] {
            let (payoff, payoff_ad) = if sign > 0. {
                (
                    MlqmcPayoff::BasketCall { strike: k },
                    MlqmcPayoff::BasketCall { strike: c(k) },
                )
            } else {
                (
                    MlqmcPayoff::BasketPut { strike: k },
                    MlqmcPayoff::BasketPut { strike: c(k) },
                )
            };
            let z = sign * gap / width;
            let density = z.norm_pdf();
            let probability = z.norm_cdf();
            let price = s * width * (density + z * probability);
            let x = try_price_gbm_mlqmc_real(&ad, &payoff_ad, &alloc).unwrap();
            let g = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &payoff, &alloc).unwrap();
            for value in [x.val, g.price] {
                assert!((value / price - 1.).abs() < 1e-12, "{value} vs {price}");
            }
            assert!((x.d1[0] - sign * probability).abs() < 1e-12);
            assert!((x.d2[0][0] * width * s - density).abs() < 1e-12);
            assert!((g.deltas.iter().sum::<f64>() - x.d1[0]).abs() < 1e-12);
            assert!((g.vegas.iter().sum::<f64>() * vol / (s * width) - density).abs() < 1e-12);
        }
        let p = MlqmcPayoff::BasketDigitalCall {
            strike: k,
            payout: 1.,
        };
        let digital = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &p, &alloc).unwrap();
        assert!((digital.price - (gap / width).norm_cdf()).abs() < 1e-12);
        // With one step, a trapezoid at strike S has half the basket payoff.
        let asian = MlqmcPayoff::ArithmeticAsianPut { strike: s };
        let value = try_price_gbm_mlqmc_real(&spec, &asian, &alloc).unwrap();
        let z = -carry / width;
        let expected = 0.5 * s * width * (z.norm_pdf() + z * z.norm_cdf());
        assert!((value / expected - 1.).abs() < 1e-12);
    }
}

fn projected_sample_average(
    alloc: &MlqmcFixedAllocation,
    d: usize,
    f: impl Fn(&[f64]) -> f64,
) -> f64 {
    let mut total = 0.;
    let n = 1 << alloc.log2_points_per_level[0];
    let mut z = vec![0.; d];
    for r in 0..alloc.replicates {
        let seed = derive_mlqmc_scramble_seed(alloc.seed, 0, r);
        let stream = ql_mc::HierarchicalSobolStream::try_new(
            d,
            alloc.sobol_family,
            alloc.direction_seed,
            seed,
            alloc.scramble_mode,
        )
        .unwrap();
        for i in 0..n {
            stream.normal_point_at(i, &mut z).unwrap();
            total += f(&z);
        }
    }
    total / (f64::from(n) * alloc.replicates as f64)
}

#[test]
fn narrow_worst_of_digitals_condition_on_the_difference_of_two_independent_normals() {
    let alloc = single_step_allocation();
    let root2 = std::f64::consts::SQRT_2;
    for (k, v1, v2, carry) in [
        (100., 1e-16, 1e-16, 0.),
        (100_f64.next_up(), 1e-15, 1e-15, 4e-16),
        (100., 1e-18, 0.22, 0.),
    ] {
        let mut spec = narrow_pair(100., v1, 0., carry);
        spec.vols[1] = v2;
        let p = MlqmcPayoff::WorstOfDigitalCall {
            strikes: vec![k; 2],
            payout: 1.,
        };
        // Z_i = A/sqrt(2) ± B, integrating A and retaining the observed B.
        let shift = carry - ((k - 100.) / 100.).ln_1p();
        let threshold = |v: f64| shift / v - 0.5 * v;
        let expected = projected_sample_average(&alloc, 2, |z| {
            let b = (z[0] - z[1]) / 2.;
            (root2 * (threshold(v1) + b).min(threshold(v2) - b)).norm_cdf()
        }) * (-carry).exp();
        let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &p, &alloc).unwrap();
        let value = try_price_gbm_mlqmc_real(&spec, &p, &alloc).unwrap();
        for got in [value, simd.price] {
            assert!((got - expected).abs() < 1e-13, "{got} vs {expected}");
        }
        if carry == 0. && v1 == v2 {
            let vega = projected_sample_average(&alloc, 2, |z| {
                -((z[0] - z[1]) / root2).norm_pdf() / root2
            });
            assert!((simd.vegas.iter().sum::<f64>() - vega).abs() < 1e-13);
        }
    }
}

#[test]
fn narrow_basket_digital_retains_the_second_order_term_after_projection() {
    let a = single_step_allocation();
    let c = Dual2::<2>::from_value;
    let v = 1e-18;
    for d in [2, 4, 8] {
        let n = d as f64;
        let s = GbmLocalVolMlqmcSpec {
            spots: vec![Dual2::variable(1., 0); d],
            vols: vec![Dual2::variable(v, 1); d],
            dividends: vec![c(0.); d],
            weights: vec![c(1. / n); d],
            corr: (0..d * d).map(|i| c(f64::from(i % d == i / d))).collect(),
            rate: c(0.),
            maturity: c(1.),
            base_steps: 1,
            scheme: MlqmcGbmScheme::AntitheticLogMilstein,
            local_vol: MlqmcLocalVol::Constant,
            pre_integrate: true,
        };
        // For iid names, log(mean(exp(v Z))) = v mean(Z) + v² m/2 + O(v³),
        // with m the mean squared residual. Integrate the normal mean.
        let m = projected_sample_average(&a, d, |z| {
            let center = z.iter().sum::<f64>() / n;
            z.iter().map(|x| (x - center).powi(2)).sum::<f64>() / n
        });
        let p = MlqmcPayoff::BasketDigitalCall {
            strike: c(1.),
            payout: c(1.),
        };
        let y = try_price_gbm_mlqmc_real(&s, &p, &a).unwrap();
        let phi = 0_f64.norm_pdf() * n.sqrt();
        assert!((y.d1[1] - 0.5 * phi * (m - 1.)).abs() < 1e-13);
        assert!((y.d2[0][0] * v + phi * (1. + 0.5 * n * (m - 1.))).abs() < 1e-13);
    }
}

#[test]
fn narrow_asian_keeps_intermediate_log_returns() {
    let a = single_step_allocation();
    let v = 1e-18;
    for n in [2, 3, 7] {
        let s = GbmLocalVolMlqmcSpec::single_asset(
            100.,
            v,
            0.,
            0.,
            1.,
            n,
            MlqmcGbmScheme::AntitheticLogMilstein,
        );
        // An earlier shock moves every remaining observation. The final
        // trapezoidal endpoint receives weight 1/(2n).
        let width = 0.5 / (n as f64).powf(1.5);
        let mut mean = 0.;
        let points = 1 << a.log2_points_per_level[0];
        for r in 0..a.replicates {
            let seed = derive_mlqmc_scramble_seed(a.seed, 0, r);
            let mut tree = HierarchicalSobolTree::try_new(
                n,
                0,
                1,
                1.,
                a.sobol_family,
                a.direction_seed,
                seed,
                a.scramble_mode,
            )
            .unwrap();
            for i in 0..points {
                let x = tree.sample_increments_at(i).unwrap().fine_dw;
                let shift = x[..n - 1]
                    .iter()
                    .enumerate()
                    .map(|(i, &dw)| (1. - (i as f64 + 0.5) / n as f64) * dw)
                    .sum::<f64>();
                let z = shift / width;
                mean += width * z.norm_pdf() + shift * z.norm_cdf();
            }
        }
        let expected = 100. * v * mean / (f64::from(points) * a.replicates as f64);
        let p = MlqmcPayoff::ArithmeticAsianCall { strike: 100. };
        let got = try_price_gbm_mlqmc_real(&s, &p, &a).unwrap();
        let g = try_price_and_greeks_gbm_mlqmc_simd_aad(&s, &p, &a).unwrap();
        assert!(
            (got / expected - 1.).abs() < 1e-12,
            "{got:e} vs {expected:e}"
        );
        assert!((g.vegas[0] * v / expected - 1.).abs() < 1e-12);
    }
}

#[test]
fn narrow_basket_preserves_scaled_cash_beyond_the_unit_normal_tail() {
    let a = MlqmcFixedAllocation {
        log2_points_per_level: vec![0],
        replicates: 1,
        ..single_step_allocation()
    };
    let spec = narrow_pair(1e300, 1e-5, 0., 0.);
    // The single residual B=(Z0-Z1)/2 fixes the conditional forward at
    // S exp(-v²/4) cosh(v B). Integrate the remaining normal at 100 digits.
    let strike = 1.0003536158979596e300;
    for (p, price, rate, vega) in [
        (
            MlqmcPayoff::BasketCall { strike },
            1.5270676758330017e-252,
            1.0806626891546955e-245,
            3.8222467375834575e-244,
        ),
        (
            MlqmcPayoff::BasketDigitalCall {
                strike,
                payout: 1e300,
            },
            1.0802806847303162e-245,
            7.641790849469497e-239,
            2.7017811297552213e-237,
        ),
    ] {
        let y = try_price_gbm_mlqmc_real(&spec, &p, &a).unwrap();
        let g = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &p, &a).unwrap();
        for (actual, expected) in [
            (y, price),
            (g.price, price),
            (g.rate_sensitivity, rate),
            (g.vegas.iter().sum::<f64>(), vega),
        ] {
            assert!(
                (actual / expected - 1.).abs() < 1e-10,
                "{actual:e} vs {expected:e}"
            );
        }
    }
}

#[test]
fn narrow_conditional_price_keeps_carry_above_one_standard_deviation() {
    let a = single_step_allocation();
    let s = GbmLocalVolMlqmcSpec::single_asset(
        100.,
        1e-8,
        0.,
        1.1e-8,
        1.,
        1,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    let p = MlqmcPayoff::EuropeanPut { strike: 100. };
    let scalar = try_price_gbm_mlqmc_real(&s, &p, &a).unwrap();
    let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&s, &p, &a).unwrap();
    // At K=S, P/S=exp(-r) Phi(-r/v+v/2) - Phi(-r/v-v/2), evaluated at 75 digits.
    let expected = 6.86195096141223e-8;
    for price in [scalar, simd.price] {
        assert!(
            (price / expected - 1.).abs() < 1e-13,
            "{price} vs {expected}"
        );
    }
    assert!((simd.deltas[0] + 0.1356660598571218).abs() < 2e-14);
    assert!((simd.vegas[0] - 21.78521758343636).abs() < 2e-13);
}

#[test]
fn narrow_base_volatility_does_not_imply_narrow_local_volatility() {
    let a = single_step_allocation();
    let mut s = narrow_pair(100., 1e-6, 0., 0.);
    s.local_vol = MlqmcLocalVol::Cev {
        beta: 2.,
        floor_ratio: 1e6,
    };
    let reference = narrow_pair(100., 1e-6 * (1e12f64 + 1.).sqrt(), 0., 0.);
    for k in [100., 50., 500.] {
        let p = MlqmcPayoff::BasketDigitalCall {
            strike: k,
            payout: 1.,
        };
        let expected = try_price_gbm_mlqmc_real(&reference, &p, &a).unwrap();
        let x = try_price_gbm_mlqmc_real(&s, &p, &a).unwrap();
        assert!((x - expected).abs() < 2e-14, "k={k} {x} vs {expected}");
    }
}

#[test]
fn narrow_conditional_calls_retain_positive_time_value_and_atm_greeks() {
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![1],
        ..single_step_allocation()
    };
    let density = std::f64::consts::TAU.sqrt().recip();
    for (s, v) in [(100., 1e-8), (1e6, 1e-16)] {
        // All uncertainty is integrated out. At the money the price is
        // S * (2 Phi(v/2) - 1) = S * v * phi(0) + O(S * v^3).
        let expected = s * v * density;
        let c = Dual2::<2>::from_value;
        let scheme = MlqmcGbmScheme::AntitheticLogMilstein;
        let spec = GbmLocalVolMlqmcSpec::single_asset(
            Dual2::variable(s, 0),
            Dual2::variable(v, 1),
            c(0.),
            c(0.),
            c(1.),
            1,
            scheme,
        );
        let jet =
            try_price_gbm_mlqmc_real(&spec, &MlqmcPayoff::EuropeanCall { strike: c(s) }, &alloc)
                .unwrap();
        assert!((jet.val / expected - 1.).abs() < 1e-13);
        assert!((jet.d1[0] - (0.5 + 0.5 * v * density)).abs() < 1e-13);
        assert!((jet.d2[0][0] * s * v - density).abs() < 1e-13);
        let spec = GbmLocalVolMlqmcSpec::single_asset(s, v, 0., 0., 1., 1, scheme);
        for (payoff, factor) in [
            (MlqmcPayoff::EuropeanCall { strike: s }, 1.),
            (MlqmcPayoff::ArithmeticAsianPut { strike: s }, 0.5),
        ] {
            let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &payoff, &alloc).unwrap();
            assert!((simd.price / (factor * expected) - 1.).abs() < 1e-13);
            assert!((simd.vegas[0] / (s * factor) - density).abs() < 1e-13);
        }
        let heston = HestonMlqmcSpec::new(s, 0., 0., 1., v * v, 1., v * v, 0., 0., 1);
        let call = HestonMlqmcPayoff::EuropeanCall { strike: s };
        let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&heston, &call, &alloc).unwrap();
        assert!((simd.price / expected - 1.).abs() < 1e-13);
        assert!((simd.delta - jet.d1[0]).abs() < 1e-13);
        assert_eq!(simd.standard_error, 0.);
    }
}

#[test]
fn narrow_conditional_digitals_keep_the_drift_vega_and_sampled_signs() {
    let alloc = single_step_allocation();
    let v = 1e-8;
    let sensitivity = -0.5 / std::f64::consts::TAU.sqrt();
    let mut gbm = GbmLocalVolMlqmcSpec::single_asset(
        100.,
        v,
        0.,
        0.,
        1.,
        1,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    gbm.weights[0] = 2.;
    let digital = MlqmcPayoff::BasketDigitalCall {
        strike: 200.,
        payout: 1.,
    };
    let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&gbm, &digital, &alloc).unwrap();
    assert!((simd.vegas[0] - sensitivity).abs() < 1e-13);
    let (_, gradient) = TapeScope::value_and_gradient(&[v], |x| {
        let c = TapeVar::from_f64;
        let asset =
            GbmLocalVolMlqmcSpec::single_asset(c(100.), x[0], c(0.), c(0.), c(1.), 1, gbm.scheme);
        let digital = MlqmcPayoff::WorstOfDigitalPut {
            strikes: vec![c(100.)],
            payout: c(1.),
        };
        try_price_gbm_mlqmc_real(&asset, &digital, &alloc).unwrap()
    });
    assert!((gradient[0] + sensitivity).abs() < 1e-13);

    // The true forward exceeds the strike by 0.6 standard deviations,
    // even though binary64 rounds its growth factor to one.
    let h = HestonMlqmcSpec::new(100., 6e-17, 0., 1., 1e-32, 1., 1e-32, 0., 0., 1);
    let digital = HestonMlqmcPayoff::DigitalCall {
        strike: 100.,
        payout: 1.,
    };
    let scalar = try_price_heston_mlqmc_real(&h, &digital, &alloc).unwrap();
    let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &digital, &alloc).unwrap();
    assert!((scalar - ql_math::norm_cdf(0.6)).abs() < 1e-13);
    assert!((simd.price - scalar).abs() < 1e-13);

    // At perfect correlation the orthogonal variance vanishes, but
    // the sampled returns e Z - e²/2 remain strictly signed.
    let e = 1e-20;
    let h = HestonMlqmcSpec::new(100., 0., 0., 1., e * e, 1., e * e, 0., 1., 1);
    for payoff in [
        digital,
        HestonMlqmcPayoff::DigitalPut {
            strike: 100.,
            payout: 1.,
        },
    ] {
        let call = matches!(payoff, HestonMlqmcPayoff::DigitalCall { .. });
        let expected = projected_sample_average(&alloc, 1, |z| {
            let x = e * z[0] - 0.5 * e * e;
            assert_ne!(x, 0.);
            f64::from((x > 0.) == call)
        });
        assert_eq!(
            try_price_heston_mlqmc_real(&h, &payoff, &alloc).unwrap(),
            expected
        );
        let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &payoff, &alloc).unwrap();
        assert_eq!(simd.price, expected);
    }
}

#[test]
fn gbm_spot_milstein_and_conditional_asian_respect_cash_units() {
    let alloc = single_step_allocation();
    for pre_integrate in [false, true] {
        let price = |unit: f64| {
            let mut spec = GbmLocalVolMlqmcSpec::single_asset(
                100. * unit,
                0.2,
                0.,
                0.,
                1.,
                1,
                MlqmcGbmScheme::AntitheticMilstein,
            );
            spec.pre_integrate = pre_integrate;
            let strike = 105. * unit;
            let payoff = if pre_integrate {
                MlqmcPayoff::ArithmeticAsianCall { strike }
            } else {
                MlqmcPayoff::EuropeanCall { strike }
            };
            let value = try_price_gbm_mlqmc_real(&spec, &payoff, &alloc).unwrap() / unit;
            let aad = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &payoff, &alloc).unwrap();
            assert!((value - aad.price / unit).abs() < 1e-10);
            (value, aad.deltas[0])
        };
        let (price0, delta0) = price(1.);
        let (price1, delta1) = price(1e-16);
        assert!(
            price0 > 0. && (price0 - price1).abs() < 1e-10,
            "pre_integrate={pre_integrate} prices={price0}, {price1}"
        );
        assert!((delta0 - delta1).abs() < 1e-10);
    }
}

#[test]
fn qe_log_normalizers_keep_their_first_order_terms_in_all_three_regions() {
    // At v=theta=e² and dt=kappa=1, psi is independent of e. Evaluate
    // the first-order log moment under each law at z=0, including the atom.
    let c = Dual2::<1>::from_value;
    let s = (1. - (-2_f64).exp()) * 0.5;
    let gamma = 0.5_f64.tanh();
    for ratio in [1., 1.9, 3.] {
        let psi = ratio * ratio * s;
        let t = ((psi - 1.2) / 0.6).clamp(0., 1.);
        let w = t.powi(3) * (10. + t * (-15. + 6. * t));
        let quad = if psi < 2. {
            -ratio * s / (2. * (1. + (1. - 0.5 * psi).sqrt()))
        } else {
            0.
        };
        let q = 2. / (1. + psi);
        let exp = ((2. * q).ln().max(0.) - q) / (q * ratio);
        let coefficient = (1. + gamma) * ((1. - w) * quad + w * exp);
        for e in [1e-16, 1e-31] {
            let r = try_evaluate_smooth_qe_step_real(
                c(e * e),
                c(0.),
                c(1.),
                c(1.),
                c(e * e),
                c(ratio * e),
                Dual2::variable(0.5, 0),
                HestonIntegratedVarRule::ExactMeanSimpson,
            )
            .unwrap();
            assert!((r.blend_weight.val - w).abs() < 2e-14);
            assert!(
                (r.excess_log_return.val / e - 0.5 * coefficient).abs() < 2e-14,
                "ratio {ratio} got {} expected {}",
                r.excess_log_return.val / e,
                0.5 * coefficient
            );
            assert!((r.excess_log_return.d1[0] / e - coefficient).abs() < 3e-14);
            if ratio == 3. {
                assert_eq!(r.next_v.val, 0.);
            }
        }
    }
}

#[test]
fn narrow_heston_digital_uses_the_same_exponential_steps_in_scalar_and_simd_risk() {
    let a = single_step_allocation();
    let e = 1e-31;
    let rho = 0.5;
    let gamma = 0.5_f64.tanh();
    let q = 2. / (1. + 4.5 * (1. - (-2_f64).exp()));
    let mean = |risk: bool| {
        projected_sample_average(&a, 1, |z| {
            // Probability q of a positive draw. Integrate the independent
            // stock shock against the first-order normalized log return.
            let draw = (q / (-z[0]).norm_cdf()).ln().max(0.);
            let avg = 1. + gamma * (draw / q - 1.);
            let x = rho * (1. + gamma) * (draw - q) / (3. * q * ((1. - rho * rho) * avg).sqrt());
            if risk {
                x.norm_pdf() * x / (rho * (1. - rho * rho))
            } else {
                x.norm_cdf()
            }
        })
    };
    let expected = mean(false);
    let drho = mean(true);
    let h = HestonMlqmcSpec::new(100., 0., 0., 1., e * e, 1., e * e, 3. * e, rho, 1);
    let p = HestonMlqmcPayoff::DigitalCall {
        strike: 100.,
        payout: 1.,
    };
    let scalar = try_price_heston_mlqmc_real(&h, &p, &a).unwrap();
    let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &p, &a).unwrap();
    for value in [scalar, simd.price] {
        assert!((value - expected).abs() < 1e-13, "{value} vs {expected}");
    }
    assert!((simd.drho - drho).abs() < 1e-12, "{} vs {drho}", simd.drho);
}

#[test]
fn smooth_qe_recovers_total_variance_for_coarse_deterministic_steps() {
    let v = 0.04;
    for (kappa, theta) in [(1.5_f64, 0.06), (10., 0.04)] {
        let exact = theta + (v - theta) * -(-kappa).exp_m1() / kappa;
        for rho in [-0.7, 1.] {
            for sigma in [0., 1e-10] {
                let f = |z| {
                    try_evaluate_smooth_qe_step_real(
                        v,
                        z,
                        1.,
                        kappa,
                        theta,
                        sigma,
                        rho,
                        HestonIntegratedVarRule::ExactMeanSimpson,
                    )
                    .unwrap()
                };
                let loaded = 0.5 * (f(1.).excess_log_return - f(-1.).excess_log_return);
                let total = loaded * loaded + f(0.).orthogonal_integrated_var;
                assert!(
                    (total - exact).abs() < 1e-10,
                    "rho={rho} total={total} exact={exact}"
                );
            }
        }
    }
}

#[test]
fn smooth_qe_tiny_positive_variance_near_barrier() {
    let spec = HestonMlqmcSpec::new(1., 0., 0., 1., 1e-24, 1., 1e-24, 0., 0., 1);
    // The barrier is 100 standard deviations below the initial log spot.
    let payoff = HestonMlqmcPayoff::DownAndOutCall {
        strike: 0.95,
        barrier: 1. - 1e-10,
    };
    let value = try_price_heston_mlqmc_real(&spec, &payoff, &single_step_allocation()).unwrap();
    assert!((value - 0.05).abs() < 1e-11, "value={value}");
}

#[test]
fn smooth_qe_tiny_positive_variance_still_partitions_digital_payoffs() {
    let spec = HestonMlqmcSpec::new(100., 0., 0., 1., 1e-24, 1., 1e-24, 0., 0., 1);
    let alloc = single_step_allocation();
    for payoff in [
        HestonMlqmcPayoff::DigitalCall {
            strike: 100.,
            payout: 1.,
        },
        HestonMlqmcPayoff::DigitalPut {
            strike: 100.,
            payout: 1.,
        },
    ] {
        let value = try_price_heston_mlqmc_real(&spec, &payoff, &alloc).unwrap();
        assert!((value - 0.5).abs() < 1e-12, "{payoff:?} value={value}");
    }
}

#[test]
fn smooth_qe_preserves_valid_moments_near_the_exponential_pole() {
    // Pure exponential branch (psi=2), 1 - A / beta = 1e-8.
    let loss = 1. - (-20.0_f64).exp();
    let sigma = 12. - (144. - (1. - 1e-8) * 320. / (3. * loss)).sqrt();
    let v = sigma * sigma * loss / 40.;
    let p = HestonParams {
        v0: v,
        kappa: 10.,
        theta: v,
        sigma_v: sigma,
        rho: 1.,
    };
    let reference = ql_mc::HestonQeStep::new(&p, 1., 0.)
        .unwrap()
        .advance(v, 0., 0.)
        .unwrap();
    let step = try_evaluate_smooth_qe_step_real(
        v,
        0.,
        1.,
        10.,
        v,
        sigma,
        1.,
        HestonIntegratedVarRule::Trapezoidal,
    )
    .unwrap();
    assert_eq!(step.blend_weight, 1.);
    assert!(
        (step.excess_log_return - reference.0).abs() < 1e-6,
        "{step:?} vs {reference:?}"
    );
}

#[test]
fn heston_smooth_qe_c2_blending_positivity_and_exact_cos_parity() {
    // 1. Direct C^2 smoothness check of single Smooth-QE step across psi in [1.2, 1.8]
    //    and strict positivity at V = 0 in deeply Feller-violating regime.
    let (dt, kappa, theta, sigma_v, rho) = (0.125, 1.0, 0.04, 0.85, -0.7);
    let z_v = 1.25;
    for &v_in in &[0.005, 0.015, 0.025, 0.04, 0.08] {
        let res_d2 = try_evaluate_smooth_qe_step_real(
            Dual2::<1>::variable(v_in, 0),
            Dual2::from_value(z_v),
            Dual2::from_value(dt),
            Dual2::from_value(kappa),
            Dual2::from_value(theta),
            Dual2::from_value(sigma_v),
            Dual2::from_value(rho),
            HestonIntegratedVarRule::ExactMeanSimpson,
        )
        .unwrap();
        assert!(res_d2.next_v.val >= 0.0);
        assert!(res_d2.next_v.all_lanes_finite());
        assert!(res_d2.excess_log_return.all_lanes_finite());

        let eps = 1e-6;
        let up = try_evaluate_smooth_qe_step_real(
            v_in + eps,
            z_v,
            dt,
            kappa,
            theta,
            sigma_v,
            rho,
            HestonIntegratedVarRule::ExactMeanSimpson,
        )
        .unwrap();
        let dn = try_evaluate_smooth_qe_step_real(
            v_in - eps,
            z_v,
            dt,
            kappa,
            theta,
            sigma_v,
            rho,
            HestonIntegratedVarRule::ExactMeanSimpson,
        )
        .unwrap();
        let fd1 = (up.next_v - dn.next_v) / (2.0 * eps);
        let fd2 = (up.next_v - 2.0 * res_d2.next_v.val + dn.next_v) / (eps * eps);
        assert!(
            (res_d2.next_v.d1[0] - fd1).abs() < 1e-6 * (1.0 + fd1.abs()),
            "Smooth-QE d1 mismatch at v={v_in} (psi={:.3}): ad={:.6} vs fd={:.6}",
            res_d2.psi.val,
            res_d2.next_v.d1[0],
            fd1
        );
        assert!(
            (res_d2.next_v.d2[0][0] - fd2).abs() < 1e-3 * (1.0 + fd2.abs()),
            "Smooth-QE d2 mismatch at v={v_in} (psi={:.3}): ad={:.6} vs fd={:.6}",
            res_d2.psi.val,
            res_d2.next_v.d2[0][0],
            fd2
        );
    }

    // Strict positivity at V = 0 in deeply Feller-violating regime across extreme shocks.
    for &z in &[-6.0, -2.0, 0.0, 2.0, 6.0, 30.0] {
        let zero_step = try_evaluate_smooth_qe_step_real(
            0.0,
            z,
            0.125,
            0.5,
            0.04,
            1.0,
            -0.9,
            HestonIntegratedVarRule::ExactMeanSimpson,
        )
        .unwrap();
        assert!(zero_step.next_v >= 0.0 && zero_step.next_v.is_finite());
        assert!(zero_step.excess_log_return.is_finite());
        assert!(zero_step.orthogonal_integrated_var > 0.0);
    }

    // 2. Exact Heston COS parity across Feller-satisfied, Feller-violating, and extreme Feller-violating regimes.
    let regimes = [
        // (label, spot, strike, r, q, T, v0, kappa, theta, sigma_v, rho, is_call)
        (
            "Feller-satisfied ATM Call",
            100.0,
            100.0,
            0.05,
            0.00,
            1.0,
            0.04,
            2.0,
            0.04,
            0.30,
            -0.70,
            true,
        ),
        (
            "Feller-violating ITM Put (2*k*th/sig^2 = 0.1875)",
            100.0,
            105.0,
            0.03,
            0.01,
            1.0,
            0.04,
            1.5,
            0.04,
            0.80,
            -0.75,
            false,
        ),
        (
            "Extreme Feller-violating OTM Call (2*k*th/sig^2 = 0.04)",
            100.0,
            110.0,
            0.02,
            0.00,
            1.0,
            0.04,
            0.5,
            0.04,
            1.00,
            -0.85,
            true,
        ),
    ];

    for (idx, &(label, s0, k, r, q, t, v0, kappa, theta, sig_v, rho, is_call)) in
        regimes.iter().enumerate()
    {
        let h_params = HestonParams {
            v0,
            kappa,
            theta,
            sigma_v: sig_v,
            rho,
        };
        let cos_exact = heston_cos_price(s0, k, t, r, q, &h_params, 256, 12.0, is_call);
        let spec = HestonMlqmcSpec::new(s0, r, q, t, v0, kappa, theta, sig_v, rho, 4);
        let payoff = if is_call {
            HestonMlqmcPayoff::EuropeanCall { strike: k }
        } else {
            HestonMlqmcPayoff::EuropeanPut { strike: k }
        };
        let cfg = MlqmcConfig {
            tolerance: 1e-2,
            max_level: 5,
            initial_max_level: 2,
            replicates: 16,
            initial_log2_points: 5,
            seed: 500 + idx as u64,
            ..Default::default()
        };
        let rep = try_price_heston_mlqmc(&spec, &payoff, &cfg).unwrap();
        assert!(
            (rep.estimate - cos_exact).abs() < 4e-2,
            "Heston COS parity failed for {label}: mlqmc={:.6} vs cos={:.6} (se={:.3e}, bias={:.3e})",
            rep.estimate,
            cos_exact,
            rep.standard_error,
            rep.estimated_bias
        );
    }

    // Also verify 2-factor pathwise Heston (use_conditional_pre_integration = false) matches COS.
    let h_params = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.70,
    };
    let cos_exact = heston_cos_price(100.0, 100.0, 1.0, 0.05, 0.0, &h_params, 256, 12.0, true);
    let mut spec_2f = HestonMlqmcSpec::new(100.0, 0.05, 0.0, 1.0, 0.04, 2.0, 0.04, 0.30, -0.70, 4);
    spec_2f.use_conditional_pre_integration = false;
    let rep_2f = try_price_heston_mlqmc(
        &spec_2f,
        &HestonMlqmcPayoff::EuropeanCall { strike: 100.0 },
        &MlqmcConfig {
            tolerance: 2e-2,
            max_level: 4,
            replicates: 16,
            initial_log2_points: 6,
            seed: 555,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (rep_2f.estimate - cos_exact).abs() < 7e-2,
        "2-factor Heston pathwise parity failed: mlqmc={:.6} vs cos={:.6}",
        rep_2f.estimate,
        cos_exact
    );
}

// ===========================================================================
// 4. Dual, Dual2, TapeVar, and 8-Lane TapeVar8 Sensitivities vs FD & Failure Contracts
// ===========================================================================

#[test]
fn ad_dual_dual2_tapevar_and_simd_tapevar8_gbm_basket_and_cross_gammas_vs_fd() {
    // 3-asset correlated Basket Call: test Deltas (3), Vegas (3), Cholesky correlations (3),
    // Rate Rho, Maturity Theta, Gammas, and Cross-Gammas d^2V/(dS_i dS_j).
    let spots = [100.0, 104.0, 96.0];
    let vols = [0.22, 0.27, 0.24];
    let divs = [0.01, 0.02, 0.015];
    let weights = [0.4, 0.35, 0.25];
    let rhos = [0.50, -0.25, 0.35]; // (1,0), (2,0), (2,1)
    let rate = 0.04;
    let maturity = 1.0;
    let strike = 100.0;

    let make_spec_f64 = |s: [f64; 3], v: [f64; 3], q: [f64; 3], rh: [f64; 3], r: f64, t: f64| {
        GbmLocalVolMlqmcSpec {
            spots: s.to_vec(),
            vols: v.to_vec(),
            dividends: q.to_vec(),
            weights: weights.to_vec(),
            corr: GbmLocalVolMlqmcSpec::correlation_matrix_from_lower(3, &rh).unwrap(),
            rate: r,
            maturity: t,
            base_steps: 2,
            scheme: MlqmcGbmScheme::AntitheticMilstein,
            local_vol: MlqmcLocalVol::ParametricSmile {
                skew: -0.15,
                convexity: 0.06,
                basket_coupling: 0.08,
            },
            pre_integrate: true,
        }
    };

    // Include a non-multiple-of-8 level count (m=2 => N=4) to exercise SIMD tail masking!
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![5, 4, 2],
        replicates: 8,
        seed: 808,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let spec_f64 = make_spec_f64(spots, vols, divs, rhos, rate, maturity);
    let payoff_f64 = MlqmcPayoff::BasketCall { strike };

    // 1. 8-lane SIMD AAD (TapeVar8 + SimdTapeScope + SimdAdjointAccumulator).
    let simd_rep = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec_f64, &payoff_f64, &alloc).unwrap();

    // 2. Forward Dual<11> (3 spots, 3 vols, 3 rhos, rate, maturity).
    let dual_spec = GbmLocalVolMlqmcSpec {
        spots: vec![
            Dual::<11>::variable(spots[0], 0),
            Dual::variable(spots[1], 1),
            Dual::variable(spots[2], 2),
        ],
        vols: vec![
            Dual::variable(vols[0], 3),
            Dual::variable(vols[1], 4),
            Dual::variable(vols[2], 5),
        ],
        dividends: divs.iter().map(|&q| Dual::from_value(q)).collect(),
        weights: weights.iter().map(|&w| Dual::from_value(w)).collect(),
        corr: GbmLocalVolMlqmcSpec::correlation_matrix_from_lower(
            3,
            &[
                Dual::variable(rhos[0], 6),
                Dual::variable(rhos[1], 7),
                Dual::variable(rhos[2], 8),
            ],
        )
        .unwrap(),
        rate: Dual::variable(rate, 9),
        maturity: Dual::variable(maturity, 10),
        base_steps: 2,
        scheme: spec_f64.scheme,
        local_vol: spec_f64.local_vol,
        pre_integrate: true,
    };
    let dual_res = try_price_gbm_mlqmc_real(
        &dual_spec,
        &MlqmcPayoff::BasketCall {
            strike: Dual::from_value(strike),
        },
        &alloc,
    )
    .unwrap();

    // 3. Scalar reverse-mode TapeVar<f64>.
    let tape_inputs = [
        spots[0], spots[1], spots[2], vols[0], vols[1], vols[2], rhos[0], rhos[1], rhos[2], rate,
        maturity,
    ];
    let (tape_val, tape_grad) = TapeScope::value_and_gradient(&tape_inputs, |v| {
        let tape_spec = GbmLocalVolMlqmcSpec {
            spots: v[0..3].to_vec(),
            vols: v[3..6].to_vec(),
            dividends: divs.iter().map(|&q| TapeVar::from_f64(q)).collect(),
            weights: weights.iter().map(|&w| TapeVar::from_f64(w)).collect(),
            corr: GbmLocalVolMlqmcSpec::correlation_matrix_from_lower(3, &v[6..9]).unwrap(),
            rate: v[9],
            maturity: v[10],
            base_steps: 2,
            scheme: spec_f64.scheme,
            local_vol: spec_f64.local_vol,
            pre_integrate: true,
        };
        try_price_gbm_mlqmc_real(
            &tape_spec,
            &MlqmcPayoff::BasketCall {
                strike: TapeVar::from_f64(strike),
            },
            &alloc,
        )
        .unwrap()
    });

    // 4. Exact agreement between 8-lane SIMD TapeVar8, Dual<11>, and scalar TapeVar<f64>.
    assert!((simd_rep.price - dual_res.val).abs() < 1e-11);
    assert!((simd_rep.price - tape_val).abs() < 1e-11);
    for i in 0..3 {
        assert!(
            (simd_rep.deltas[i] - dual_res.d[i]).abs() < 1e-10,
            "delta[{i}] SIMD vs Dual mismatch"
        );
        assert!(
            (simd_rep.deltas[i] - tape_grad[i]).abs() < 1e-10,
            "delta[{i}] SIMD vs TapeVar mismatch"
        );
        assert!(
            (simd_rep.vegas[i] - dual_res.d[3 + i]).abs() < 1e-10,
            "vega[{i}] SIMD vs Dual mismatch"
        );
        assert!(
            (simd_rep.vegas[i] - tape_grad[3 + i]).abs() < 1e-10,
            "vega[{i}] SIMD vs TapeVar mismatch"
        );
        assert!(
            (simd_rep.corr_lower_sensitivities[i] - dual_res.d[6 + i]).abs() < 1e-10,
            "corr[{i}] SIMD vs Dual mismatch"
        );
        assert!(
            (simd_rep.corr_lower_sensitivities[i] - tape_grad[6 + i]).abs() < 1e-10,
            "corr[{i}] SIMD vs TapeVar mismatch"
        );
    }
    assert!((simd_rep.rate_sensitivity - dual_res.d[9]).abs() < 1e-10);
    assert!((simd_rep.rate_sensitivity - tape_grad[9]).abs() < 1e-10);
    assert!((simd_rep.maturity_sensitivity - dual_res.d[10]).abs() < 1e-10);
    assert!((simd_rep.maturity_sensitivity - tape_grad[10]).abs() < 1e-10);

    // 5. Dual2<6> (3 spots + 3 vols) for Gammas, Cross-Gammas d^2V/(dS_i dS_j), and Vannas vs Central FD.
    let d2_spec = GbmLocalVolMlqmcSpec {
        spots: vec![
            Dual2::<6>::variable(spots[0], 0),
            Dual2::variable(spots[1], 1),
            Dual2::variable(spots[2], 2),
        ],
        vols: vec![
            Dual2::variable(vols[0], 3),
            Dual2::variable(vols[1], 4),
            Dual2::variable(vols[2], 5),
        ],
        dividends: divs.iter().map(|&q| Dual2::from_value(q)).collect(),
        weights: weights.iter().map(|&w| Dual2::from_value(w)).collect(),
        corr: GbmLocalVolMlqmcSpec::correlation_matrix_from_lower(3, &rhos.map(Dual2::from_value))
            .unwrap(),
        rate: Dual2::from_value(rate),
        maturity: Dual2::from_value(maturity),
        base_steps: 2,
        scheme: spec_f64.scheme,
        local_vol: spec_f64.local_vol,
        pre_integrate: true,
    };
    let d2_res = try_price_gbm_mlqmc_real(
        &d2_spec,
        &MlqmcPayoff::BasketCall {
            strike: Dual2::from_value(strike),
        },
        &alloc,
    )
    .unwrap();

    // Central FD checks for Deltas, Vegas, Correlations, Rate, Maturity, Gammas, and Cross-Gammas.
    let eps_s = 1e-3;
    let eps_v = 1e-4;
    let eps_r = 1e-4;
    let eval_f = |s: [f64; 3], v: [f64; 3], rh: [f64; 3], r: f64, t: f64| -> f64 {
        try_price_gbm_mlqmc_real(&make_spec_f64(s, v, divs, rh, r, t), &payoff_f64, &alloc).unwrap()
    };
    let f0 = eval_f(spots, vols, rhos, rate, maturity);

    for i in 0..3 {
        let (mut sp, mut sm) = (spots, spots);
        sp[i] += eps_s;
        sm[i] -= eps_s;
        let fp = eval_f(sp, vols, rhos, rate, maturity);
        let fm = eval_f(sm, vols, rhos, rate, maturity);
        let fd_delta = (fp - fm) / (2.0 * eps_s);
        let fd_gamma = (fp - 2.0 * f0 + fm) / (eps_s * eps_s);
        assert!(
            (simd_rep.deltas[i] - fd_delta).abs() < 1e-5 * (1.0 + fd_delta.abs()),
            "delta[{i}] vs FD: ad={:.6} fd={:.6}",
            simd_rep.deltas[i],
            fd_delta
        );
        assert!(
            (d2_res.d2[i][i] - fd_gamma).abs() < 5e-4 * (1.0 + fd_gamma.abs()),
            "gamma[{i},{i}] vs FD: ad={:.6} fd={:.6}",
            d2_res.d2[i][i],
            fd_gamma
        );

        let (mut vp, mut vm) = (vols, vols);
        vp[i] += eps_v;
        vm[i] -= eps_v;
        let fd_vega = (eval_f(spots, vp, rhos, rate, maturity)
            - eval_f(spots, vm, rhos, rate, maturity))
            / (2.0 * eps_v);
        assert!(
            (simd_rep.vegas[i] - fd_vega).abs() < 1e-4 * (1.0 + fd_vega.abs()),
            "vega[{i}] vs FD: ad={:.6} fd={:.6}",
            simd_rep.vegas[i],
            fd_vega
        );

        let (mut rp, mut rm) = (rhos, rhos);
        rp[i] += eps_r;
        rm[i] -= eps_r;
        let fd_cega = (eval_f(spots, vols, rp, rate, maturity)
            - eval_f(spots, vols, rm, rate, maturity))
            / (2.0 * eps_r);
        assert!(
            (simd_rep.corr_lower_sensitivities[i] - fd_cega).abs() < 1e-4 * (1.0 + fd_cega.abs()),
            "corr[{i}] vs FD: ad={:.6} fd={:.6}",
            simd_rep.corr_lower_sensitivities[i],
            fd_cega
        );
    }

    // Cross-Gammas d^2V/(dS_i dS_j) for all i < j.
    for i in 0..3 {
        for j in (i + 1)..3 {
            let mut spp = spots;
            spp[i] += eps_s;
            spp[j] += eps_s;
            let mut spm = spots;
            spm[i] += eps_s;
            spm[j] -= eps_s;
            let mut smp = spots;
            smp[i] -= eps_s;
            smp[j] += eps_s;
            let mut smm = spots;
            smm[i] -= eps_s;
            smm[j] -= eps_s;
            let fd_cross = (eval_f(spp, vols, rhos, rate, maturity)
                - eval_f(spm, vols, rhos, rate, maturity)
                - eval_f(smp, vols, rhos, rate, maturity)
                + eval_f(smm, vols, rhos, rate, maturity))
                / (4.0 * eps_s * eps_s);
            assert!(
                (d2_res.d2[i][j] - fd_cross).abs() < 5e-4 * (1.0 + fd_cross.abs()),
                "cross-gamma[{i},{j}] vs FD: ad={:.6} fd={:.6}",
                d2_res.d2[i][j],
                fd_cross
            );
        }
    }

    // Rate and maturity FD verification.
    let fd_rate = (eval_f(spots, vols, rhos, rate + eps_r, maturity)
        - eval_f(spots, vols, rhos, rate - eps_r, maturity))
        / (2.0 * eps_r);
    assert!((simd_rep.rate_sensitivity - fd_rate).abs() < 1e-4 * (1.0 + fd_rate.abs()));
    let fd_mat = (eval_f(spots, vols, rhos, rate, maturity + eps_r)
        - eval_f(spots, vols, rhos, rate, maturity - eps_r))
        / (2.0 * eps_r);
    assert!((simd_rep.maturity_sensitivity - fd_mat).abs() < 1e-4 * (1.0 + fd_mat.abs()));

    // 6. Verify strictly constant peak tape memory as point count quadruples.
    let bigger_alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![7, 6, 4],
        replicates: 8,
        ..alloc
    };
    let simd_big =
        try_price_and_greeks_gbm_mlqmc_simd_aad(&spec_f64, &payoff_f64, &bigger_alloc).unwrap();
    assert_eq!(simd_rep.prefix_ops, simd_big.prefix_ops);
    assert_eq!(
        simd_rep.peak_tape_ops, simd_big.peak_tape_ops,
        "SIMD AAD peak tape ops must stay strictly constant across 4x more points"
    );
    assert!(simd_big.chunks_processed > simd_rep.chunks_processed);
}

#[test]
fn ad_dual_dual2_tapevar_and_simd_tapevar8_heston_greeks_vs_fd() {
    // Test in a Feller-violating regime so paths actively exercise the C^2 quintic blend [1.2, 1.8]!
    let (s0, r, q, t, v0, kappa, theta, sig_v, rho, k) =
        (100.0, 0.04, 0.01, 1.0, 0.04, 1.5, 0.04, 0.70, -0.65, 100.0);
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![5, 4, 2],
        replicates: 8,
        seed: 909,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let spec_f64 = HestonMlqmcSpec::new(s0, r, q, t, v0, kappa, theta, sig_v, rho, 4);
    let payoff_f64 = HestonMlqmcPayoff::EuropeanCall { strike: k };

    let simd_rep =
        try_price_and_greeks_heston_mlqmc_simd_aad(&spec_f64, &payoff_f64, &alloc).unwrap();

    // Forward Dual2<5> (spot, v0, kappa, sigma_v, rho) checking first-order AND Gamma/Vanna.
    let d2_spec = HestonMlqmcSpec::new(
        Dual2::<5>::variable(s0, 0),
        Dual2::from_value(r),
        Dual2::from_value(q),
        Dual2::from_value(t),
        Dual2::variable(v0, 1),
        Dual2::variable(kappa, 2),
        Dual2::from_value(theta),
        Dual2::variable(sig_v, 3),
        Dual2::variable(rho, 4),
        4,
    );
    let d2_res = try_price_heston_mlqmc_real(
        &d2_spec,
        &HestonMlqmcPayoff::EuropeanCall {
            strike: Dual2::from_value(k),
        },
        &alloc,
    )
    .unwrap();

    // Scalar TapeVar<f64>.
    let (tval, tgrad) = TapeScope::value_and_gradient(&[s0, v0, sig_v, rho], |v| {
        let t_spec = HestonMlqmcSpec::new(
            v[0],
            TapeVar::from_f64(r),
            TapeVar::from_f64(q),
            TapeVar::from_f64(t),
            v[1],
            TapeVar::from_f64(kappa),
            TapeVar::from_f64(theta),
            v[2],
            v[3],
            4,
        );
        try_price_heston_mlqmc_real(
            &t_spec,
            &HestonMlqmcPayoff::EuropeanCall {
                strike: TapeVar::from_f64(k),
            },
            &alloc,
        )
        .unwrap()
    });

    assert!((simd_rep.price - d2_res.val).abs() < 1e-11);
    assert!((simd_rep.price - tval).abs() < 1e-11);
    assert!((simd_rep.delta - d2_res.d1[0]).abs() < 1e-10);
    assert!((simd_rep.delta - tgrad[0]).abs() < 1e-10);
    assert!((simd_rep.dv0 - d2_res.d1[1]).abs() < 1e-10);
    assert!((simd_rep.dv0 - tgrad[1]).abs() < 1e-10);
    assert!((simd_rep.dkappa - d2_res.d1[2]).abs() < 1e-10);
    assert!((simd_rep.dsigma_v - d2_res.d1[3]).abs() < 1e-10);
    assert!((simd_rep.dsigma_v - tgrad[2]).abs() < 1e-10);
    assert!((simd_rep.drho - d2_res.d1[4]).abs() < 1e-10);
    assert!((simd_rep.drho - tgrad[3]).abs() < 1e-10);

    // Central FD checks for all Heston sensitivities + Gamma.
    let eval_h =
        |s: f64, rr: f64, qq: f64, tt: f64, vv: f64, ka: f64, th: f64, sv: f64, rh: f64| {
            try_price_heston_mlqmc_real(
                &HestonMlqmcSpec::new(s, rr, qq, tt, vv, ka, th, sv, rh, 4),
                &payoff_f64,
                &alloc,
            )
            .unwrap()
        };
    let h0 = eval_h(s0, r, q, t, v0, kappa, theta, sig_v, rho);
    let es = 1e-3;
    let fp = eval_h(s0 + es, r, q, t, v0, kappa, theta, sig_v, rho);
    let fm = eval_h(s0 - es, r, q, t, v0, kappa, theta, sig_v, rho);
    let fd_delta = (fp - fm) / (2.0 * es);
    let fd_gamma = (fp - 2.0 * h0 + fm) / (es * es);
    assert!((simd_rep.delta - fd_delta).abs() < 1e-5 * (1.0 + fd_delta.abs()));
    assert!((d2_res.d2[0][0] - fd_gamma).abs() < 5e-4 * (1.0 + fd_gamma.abs()));

    let e = 1e-5;
    let fd_dv0 = (eval_h(s0, r, q, t, v0 + e, kappa, theta, sig_v, rho)
        - eval_h(s0, r, q, t, v0 - e, kappa, theta, sig_v, rho))
        / (2.0 * e);
    let fd_dk = (eval_h(s0, r, q, t, v0, kappa + e, theta, sig_v, rho)
        - eval_h(s0, r, q, t, v0, kappa - e, theta, sig_v, rho))
        / (2.0 * e);
    let fd_dth = (eval_h(s0, r, q, t, v0, kappa, theta + e, sig_v, rho)
        - eval_h(s0, r, q, t, v0, kappa, theta - e, sig_v, rho))
        / (2.0 * e);
    let fd_dsv = (eval_h(s0, r, q, t, v0, kappa, theta, sig_v + e, rho)
        - eval_h(s0, r, q, t, v0, kappa, theta, sig_v - e, rho))
        / (2.0 * e);
    let fd_drho = (eval_h(s0, r, q, t, v0, kappa, theta, sig_v, rho + e)
        - eval_h(s0, r, q, t, v0, kappa, theta, sig_v, rho - e))
        / (2.0 * e);
    let fd_dr = (eval_h(s0, r + e, q, t, v0, kappa, theta, sig_v, rho)
        - eval_h(s0, r - e, q, t, v0, kappa, theta, sig_v, rho))
        / (2.0 * e);
    let fd_dq = (eval_h(s0, r, q + e, t, v0, kappa, theta, sig_v, rho)
        - eval_h(s0, r, q - e, t, v0, kappa, theta, sig_v, rho))
        / (2.0 * e);
    let fd_dt = (eval_h(s0, r, q, t + e, v0, kappa, theta, sig_v, rho)
        - eval_h(s0, r, q, t - e, v0, kappa, theta, sig_v, rho))
        / (2.0 * e);

    assert!((simd_rep.dv0 - fd_dv0).abs() < 1e-3 * (1.0 + fd_dv0.abs()));
    assert!((simd_rep.dkappa - fd_dk).abs() < 1e-3 * (1.0 + fd_dk.abs()));
    assert!((simd_rep.dtheta - fd_dth).abs() < 1e-3 * (1.0 + fd_dth.abs()));
    assert!((simd_rep.dsigma_v - fd_dsv).abs() < 1e-3 * (1.0 + fd_dsv.abs()));
    assert!((simd_rep.drho - fd_drho).abs() < 1e-3 * (1.0 + fd_drho.abs()));
    assert!((simd_rep.drate - fd_dr).abs() < 1e-3 * (1.0 + fd_dr.abs()));
    assert!((simd_rep.ddiv - fd_dq).abs() < 1e-3 * (1.0 + fd_dq.abs()));
    assert!((simd_rep.dmaturity - fd_dt).abs() < 1e-3 * (1.0 + fd_dt.abs()));

    // Constant peak tape ops across 4x more QMC points.
    let big_alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![7, 6, 4],
        replicates: 8,
        ..alloc
    };
    let simd_big =
        try_price_and_greeks_heston_mlqmc_simd_aad(&spec_f64, &payoff_f64, &big_alloc).unwrap();
    assert_eq!(simd_rep.prefix_ops, simd_big.prefix_ops);
    assert_eq!(simd_rep.peak_tape_ops, simd_big.peak_tape_ops);
}

#[test]
fn mlqmc_dimension_overflow_is_rejected_before_bridge_allocation() {
    let oversized = usize::MAX / 2 + 2;
    for (steps, level) in [
        (oversized, 1),
        (2, usize::BITS as usize - 1),
        (1, usize::MAX),
    ] {
        assert!(matches!(
            MlqmcConfig::check_dimension(1, steps, level),
            Err(MlqmcError::DimensionExceeded { .. })
        ));
    }
    assert!(matches!(
        HierarchicalSobolTree::try_new(
            oversized,
            1,
            1,
            1.,
            SobolFamily::JoeKuoD6,
            1,
            17,
            MlqmcScrambleMode::OwenDigitalNet
        ),
        Err(MlqmcError::DimensionExceeded { .. })
    ));
}

#[test]
fn mlqmc_replicates_do_not_reuse_scrambles_across_levels() {
    let cfg = MlqmcConfig {
        seed: 30205,
        replicates: 128,
        max_level: 1,
        initial_log2_points: 1,
        ..Default::default()
    };
    // The raw 32-bit seeds collide at (0, 51) and (1, 113).
    let mut used = std::collections::HashSet::new();
    let mut counts = [0; 2];
    adaptive_mlqmc_with_cost(&cfg, |level, seed, ordinal| {
        if ordinal == 0 {
            let r = counts[level];
            assert_ne!(seed, 0);
            assert!(used.insert(seed), "duplicate scramble at ({level}, {r})");
            if (level, r) != (1, 113) {
                assert_eq!(seed, derive_mlqmc_scramble_seed(cfg.seed, level, r));
            }
            counts[level] += 1;
        }
        Ok((0., 1.))
    })
    .unwrap();
    assert_eq!(counts, [cfg.replicates; 2]);
}

#[test]
fn mlqmc_burley_resolves_effective_collisions_across_levels() {
    let cfg = MlqmcConfig {
        seed: 247,
        replicates: 1760,
        max_level: 1,
        initial_log2_points: 1,
        scramble_mode: MlqmcScrambleMode::QuantLibBurley,
        ..Default::default()
    };
    // These labels yield distinct seeds with the same first MT word.
    let word = |seed| ql_mc::Mt19937UniformRng::new(u64::from(seed)).next_u32();
    assert_eq!(
        word(derive_mlqmc_scramble_seed(cfg.seed, 0, 1386)),
        word(derive_mlqmc_scramble_seed(cfg.seed, 1, 1758))
    );
    let mut counts = [0; 2];
    let mut used = std::collections::HashSet::new();
    adaptive_mlqmc_with_cost(&cfg, |level, seed, ordinal| {
        if ordinal == 0 {
            let r = counts[level];
            assert!(
                used.insert(word(seed)),
                "shared first group at ({level}, {r})"
            );
            if (level, r) != (1, 1758) {
                assert_eq!(seed, derive_mlqmc_scramble_seed(cfg.seed, level, r));
            }
            counts[level] += 1;
        }
        Ok((0., 1.))
    })
    .unwrap();
    assert_eq!(counts, [cfg.replicates; 2]);
}

#[test]
fn mlqmc_collision_replacement_preserves_later_unique_streams() {
    // At base seed 65 a duplicate at (8,26918) and (10,15852) would
    // displace (14,12476) if we only reserved previously visited streams.
    struct Probe;
    impl MlqmcLevelEvaluator for Probe {
        fn eval_range(
            &mut self,
            level: usize,
            replicate: usize,
            seed: u32,
            _start: u32,
            count: u32,
        ) -> Result<(f64, f64), MlqmcError> {
            if replicate == 12476 {
                assert_eq!(seed, derive_mlqmc_scramble_seed(65, level, replicate));
            }
            Ok((f64::from(seed), f64::from(count)))
        }
    }
    estimate_rqmc_variance_rate(14, 1, 2, 26919, 65, &mut Probe).unwrap();
}

#[test]
fn mlqmc_sampling_error_and_stopping_rule_are_independent_of_cash_units() {
    let simulate = |unit: f64, tolerance: f64| {
        let config = MlqmcConfig {
            max_level: 1,
            initial_max_level: 1,
            tolerance: tolerance * unit,
            initial_log2_points: 1,
            max_log2_points: 1,
            replicates: 8,
            ..Default::default()
        };
        adaptive_mlqmc_with_cost(&config, |level, seed, _| {
            let payoff = if level > 0 {
                0.
            } else if seed % 2 == 0 {
                unit
            } else {
                -unit
            };
            Ok((payoff, 1.))
        })
    };
    let reference = simulate(1., 2.).unwrap();
    assert!(reference.standard_error > 0.3);
    for unit in [1., 1e-170, 1e-200, 1e154] {
        assert_eq!(simulate(unit, 1e-3), Err(MlqmcError::SampleLimitExceeded));
        let v = simulate(unit, 2.).unwrap();
        assert!((v.estimate / unit - reference.estimate).abs() < 1e-12);
        assert!((v.standard_error / unit - reference.standard_error).abs() < 1e-12);
        assert_eq!(v.levels[0].standard_error, v.standard_error);
    }

    let simd = |unit| {
        let mut spec = GbmLocalVolMlqmcSpec::single_asset(
            100. * unit,
            0.2,
            0.,
            0.,
            1.,
            1,
            MlqmcGbmScheme::AntitheticLogMilstein,
        );
        spec.pre_integrate = false;
        try_price_and_greeks_gbm_mlqmc_simd_aad(
            &spec,
            &MlqmcPayoff::EuropeanCall {
                strike: 100. * unit,
            },
            &single_step_allocation(),
        )
        .unwrap()
    };
    let raw = simd(1.);
    assert!(raw.standard_error > 0.);
    let small = simd(1e-170);
    assert!((small.standard_error / 1e-170 - raw.standard_error).abs() < 1e-10);
}

#[test]
fn mlqmc_convergence_rates_remain_defined_when_cash_squares_underflow() {
    let rates = |unit| {
        let mut spec = GbmLocalVolMlqmcSpec::single_asset(
            unit,
            0.2,
            0.,
            0.03,
            1.,
            2,
            MlqmcGbmScheme::AntitheticMilstein,
        );
        spec.pre_integrate = false;
        let payoff = MlqmcPayoff::EuropeanCall { strike: unit };
        let cfg = MlqmcConfig::default();
        let levels = try_estimate_gbm_mlqmc_rates(&spec, &payoff, 3, 4, &cfg).unwrap();
        let rqmc = try_estimate_gbm_rqmc_variance_rate(&spec, &payoff, 0, 2, 5, &cfg).unwrap();
        (levels.beta, rqmc.variance_decay_rate)
    };
    let raw = rates(1.);
    let small = rates(1e-170);
    assert!(raw.0 > 0. && raw.1 > 0.);
    assert!((raw.0 - small.0).abs() < 1e-10);
    assert!((raw.1 - small.1).abs() < 1e-10);
}

#[test]
fn mlqmc_weak_bias_remains_finite_for_small_positive_order() {
    let cfg = MlqmcConfig {
        weak_order_alpha: Some(1e-18),
        max_level: 1,
        ..Default::default()
    };
    let report = adaptive_mlqmc_with_cost(&cfg, |level, _, _| {
        Ok((if level == 0 { 1. } else { 1e-18 }, 1.))
    })
    .unwrap();
    assert!((report.estimated_bias - std::f64::consts::LOG2_E).abs() < 1e-14);
    assert!(!report.tolerance_met);
}

#[test]
fn failure_contracts_and_zero_tape_leaks() {
    // 1. Config and dimension failure contracts.
    let bad_reps = MlqmcConfig {
        replicates: 4,
        ..Default::default()
    };
    assert!(matches!(
        bad_reps.validate(),
        Err(MlqmcError::InvalidInput(_))
    ));

    let bad_tol = MlqmcConfig {
        tolerance: 0.0,
        ..Default::default()
    };
    assert!(matches!(
        bad_tol.validate(),
        Err(MlqmcError::InvalidInput(_))
    ));

    assert!(matches!(
        MlqmcConfig::check_dimension(100, 16, 4),
        Err(MlqmcError::DimensionExceeded {
            required: 25_600,
            max: MAX_SOBOL_DIMENSION
        })
    ));
    // Exact boundary MAX_SOBOL_DIMENSION = 21_200 succeeds (265 * 5 * 2^4 = 21_200).
    assert_eq!(
        MlqmcConfig::check_dimension(265, 5, 4).unwrap(),
        MAX_SOBOL_DIMENSION
    );
    let mut max_dim_tree = HierarchicalSobolTree::try_new(
        5,
        4,
        265,
        1.0,
        SobolFamily::JoeKuoD6,
        1,
        17,
        MlqmcScrambleMode::OwenDigitalNet,
    )
    .unwrap();
    let max_inc = max_dim_tree.sample_increments_at(0).unwrap();
    assert_eq!(max_inc.fine_dw.len(), MAX_SOBOL_DIMENSION);
    assert!(max_inc.fine_dw.iter().all(|v| v.is_finite()));

    // SampleLimitExceeded when max_log2_points is too small for the requested tolerance.
    let tight_cap = MlqmcConfig {
        tolerance: 1e-9,
        max_level: 2,
        replicates: 8,
        initial_log2_points: 2,
        max_log2_points: 3,
        seed: 5,
        ..Default::default()
    };
    assert!(matches!(
        adaptive_mlqmc_with_cost(&tight_cap, |_, s, _| Ok(((s & 1) as f64, 1.0))),
        Err(MlqmcError::SampleLimitExceeded)
    ));

    // Invalid non-D6 direction_seed == 0, invalid CEV / ParametricSmile, invalid Heston rho.
    assert!(matches!(
        (MlqmcConfig {
            sobol_family: SobolFamily::Kuo,
            direction_seed: 0,
            ..Default::default()
        })
        .validate(),
        Err(MlqmcError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_heston_mlqmc(
            &HestonMlqmcSpec::new(100.0, 0.05, 0.0, 1.0, 0.04, 2.0, 0.04, 0.3, 1.2, 4),
            &HestonMlqmcPayoff::EuropeanCall { strike: 100.0 },
            &MlqmcConfig::default(),
        ),
        Err(MlqmcError::InvalidInput(_))
    ));

    // Zero scramble seed rejected.
    assert!(
        HierarchicalSobolTree::try_new(
            2,
            1,
            1,
            1.0,
            SobolFamily::JoeKuoD6,
            1,
            0,
            MlqmcScrambleMode::OwenDigitalNet,
        )
        .is_err()
    );

    // Non-SPD correlation matrix rejected.
    let bad_corr_spec = GbmLocalVolMlqmcSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.2, 0.2],
        dividends: vec![0.0, 0.0],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, 1.0, 1.0, 1.0],
        rate: 0.05,
        maturity: 1.0,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    assert!(matches!(
        try_price_gbm_mlqmc(
            &bad_corr_spec,
            &MlqmcPayoff::BasketCall { strike: 100.0 },
            &MlqmcConfig::default()
        ),
        Err(MlqmcError::InvalidCorrelation(_))
    ));

    // Closure allocator propagates non-finite draws cleanly.
    assert!(matches!(
        adaptive_mlqmc_with_cost(&MlqmcConfig::default(), |_, _, _| Ok((f64::NAN, 1.0))),
        Err(MlqmcError::Numerical(_))
    ));
    assert_ne!(
        derive_mlqmc_scramble_seed(0, 0, 0),
        0,
        "derived scramble seed must never be zero"
    );

    // 2. Zero scalar TapeScope leaks on error (both validation failure and mid-run QE moment failure).
    let _scalar_guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(3.0));
    let y = x * x + TapeVar::from_f64(1.0);
    let len_before = TapeScope::with_active(|t| t.len());
    let mark_before = TapeScope::with_active(|t| t.mark());

    let bad_alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![4],
        replicates: 2,
        seed: 1,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    // Invalid correlation triggers rollback after recording prefix operations? Even better:
    // put an invalid negative strike on a valid TapeVar market so Cholesky records tape ops
    // BEFORE failing in prepare_payoff_generic -> must roll back EVERY node!
    let valid_tape_spec = GbmLocalVolMlqmcSpec::single_asset(
        x,
        TapeVar::from_f64(0.2),
        TapeVar::from_f64(0.0),
        TapeVar::from_f64(0.05),
        TapeVar::from_f64(1.0),
        2,
        MlqmcGbmScheme::AntitheticMilstein,
    );
    let err1 = try_price_gbm_mlqmc_real(
        &valid_tape_spec,
        &MlqmcPayoff::EuropeanCall {
            strike: TapeVar::from_f64(-5.0),
        },
        &bad_alloc,
    );
    assert!(err1.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    // Heston QE-M mid-step exponential moment failure (Trapezoidal, positive rho = 0.95,
    // kappa = 20.0, sigma_v = 15.0, dt = 1.0 => rel_e > 1.0, den_e < 0) records tape ops
    // before failing -> TapeScope::rollback_on_err must restore exact length and mark!
    let mut explosive_heston = HestonMlqmcSpec::new(
        x,
        TapeVar::from_f64(0.02),
        TapeVar::from_f64(0.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(20.0),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(15.0),
        TapeVar::from_f64(0.95),
        1,
    );
    explosive_heston.integrated_var_rule = HestonIntegratedVarRule::Trapezoidal;
    let err2 = try_price_heston_mlqmc_real(
        &explosive_heston,
        &HestonMlqmcPayoff::EuropeanCall {
            strike: TapeVar::from_f64(3.0),
        },
        &bad_alloc,
    );
    assert!(matches!(err2, Err(MlqmcError::Numerical(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    // Outer scalar tape remains completely intact and differentiable.
    let grad = TapeScope::gradient_from(y);
    assert!((grad.gradient(x) - 6.0).abs() < 1e-14);

    // 3. Zero outer SimdTapeScope leaks on both Ok and Err of SIMD AAD entry points.
    let _outer_simd = SimdTapeScope::guard();
    let sx = SimdTapeScope::input_splat(4.0);
    let sy = sx * sx * sx;
    let simd_len_before = SimdTapeScope::with_active(|t| t.len());
    let simd_id_before = SimdTapeScope::with_active(|t| t.tape_id);

    let ok_gbm = GbmLocalVolMlqmcSpec::single_asset(
        100.0,
        0.2,
        0.0,
        0.05,
        1.0,
        2,
        MlqmcGbmScheme::AntitheticMilstein,
    );
    let _ = try_price_and_greeks_gbm_mlqmc_simd_aad(
        &ok_gbm,
        &MlqmcPayoff::EuropeanCall { strike: 100.0 },
        &bad_alloc,
    )
    .unwrap();
    let _ = try_price_and_greeks_gbm_mlqmc_simd_aad(
        &ok_gbm,
        &MlqmcPayoff::EuropeanCall { strike: -1.0 },
        &bad_alloc,
    )
    .unwrap_err();
    let mut explosive_heston_f64 =
        HestonMlqmcSpec::new(100.0, 0.02, 0.0, 1.0, 0.04, 20.0, 0.04, 15.0, 0.95, 1);
    explosive_heston_f64.integrated_var_rule = HestonIntegratedVarRule::Trapezoidal;
    let _ = try_price_and_greeks_heston_mlqmc_simd_aad(
        &explosive_heston_f64,
        &HestonMlqmcPayoff::EuropeanCall { strike: 100.0 },
        &bad_alloc,
    )
    .unwrap_err();

    assert_eq!(SimdTapeScope::with_active(|t| t.len()), simd_len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.tape_id), simd_id_before);
    let outer_g = SimdTapeScope::gradient_from(sy);
    assert!((outer_g.gradient(sx)[0] - 48.0).abs() < 1e-13);
}

#[test]
fn preintegrated_multi_asset_digital_and_asian_ad_and_simd_aad_vs_fd() {
    // 2-asset correlated Basket Digital Call & 2-asset Arithmetic Asian Call:
    // verify Dual, Dual2 (including Cross-Gamma), TapeVar, and 8-lane TapeVar8 vs central FD.
    let spots = [100.0, 102.0];
    let vols = [0.22, 0.26];
    let divs = [0.01, 0.02];
    let weights = [0.55, 0.45];
    let rho = 0.45;
    let rate = 0.04;
    let maturity = 1.0;
    let strike = 100.0;

    let make_spec = |s: [f64; 2], v: [f64; 2], rh: f64| GbmLocalVolMlqmcSpec {
        spots: s.to_vec(),
        vols: v.to_vec(),
        dividends: divs.to_vec(),
        weights: weights.to_vec(),
        corr: vec![1.0, rh, rh, 1.0],
        rate,
        maturity,
        base_steps: 4,
        scheme: MlqmcGbmScheme::AntitheticMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };

    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![5, 4],
        replicates: 8,
        seed: 717,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };

    for payoff in [
        MlqmcPayoff::BasketDigitalCall {
            strike,
            payout: 10.0,
        },
        MlqmcPayoff::ArithmeticAsianCall { strike },
    ] {
        let spec_f64 = make_spec(spots, vols, rho);
        let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec_f64, &payoff, &alloc).unwrap();

        let d2_spec = GbmLocalVolMlqmcSpec {
            spots: vec![
                Dual2::<3>::variable(spots[0], 0),
                Dual2::variable(spots[1], 1),
            ],
            vols: vec![Dual2::from_value(vols[0]), Dual2::from_value(vols[1])],
            dividends: vec![Dual2::from_value(divs[0]), Dual2::from_value(divs[1])],
            weights: vec![Dual2::from_value(weights[0]), Dual2::from_value(weights[1])],
            corr: GbmLocalVolMlqmcSpec::correlation_matrix_from_lower(
                2,
                &[Dual2::variable(rho, 2)],
            )
            .unwrap(),
            rate: Dual2::from_value(rate),
            maturity: Dual2::from_value(maturity),
            base_steps: 4,
            scheme: MlqmcGbmScheme::AntitheticMilstein,
            local_vol: MlqmcLocalVol::Constant,
            pre_integrate: true,
        };
        let d2_payoff = match &payoff {
            MlqmcPayoff::BasketDigitalCall { strike, payout } => MlqmcPayoff::BasketDigitalCall {
                strike: Dual2::from_value(*strike),
                payout: Dual2::from_value(*payout),
            },
            MlqmcPayoff::ArithmeticAsianCall { strike } => MlqmcPayoff::ArithmeticAsianCall {
                strike: Dual2::from_value(*strike),
            },
            _ => unreachable!(),
        };
        let d2 = try_price_gbm_mlqmc_real(&d2_spec, &d2_payoff, &alloc).unwrap();

        assert!((simd.price - d2.val).abs() < 1e-11);
        assert!((simd.deltas[0] - d2.d1[0]).abs() < 1e-10);
        assert!((simd.deltas[1] - d2.d1[1]).abs() < 1e-10);
        assert!((simd.corr_lower_sensitivities[0] - d2.d1[2]).abs() < 1e-10);

        let es = 1e-3;
        let er = 1e-4;
        let eval_f = |s: [f64; 2], v: [f64; 2], rh: f64| {
            try_price_gbm_mlqmc_real(&make_spec(s, v, rh), &payoff, &alloc).unwrap()
        };
        let fd_d0 = (eval_f([spots[0] + es, spots[1]], vols, rho)
            - eval_f([spots[0] - es, spots[1]], vols, rho))
            / (2.0 * es);
        let fd_d1 = (eval_f([spots[0], spots[1] + es], vols, rho)
            - eval_f([spots[0], spots[1] - es], vols, rho))
            / (2.0 * es);
        let fd_v0 = (eval_f(spots, [vols[0] + er, vols[1]], rho)
            - eval_f(spots, [vols[0] - er, vols[1]], rho))
            / (2.0 * er);
        let fd_rho = (eval_f(spots, vols, rho + er) - eval_f(spots, vols, rho - er)) / (2.0 * er);
        let fd_cross = (eval_f([spots[0] + es, spots[1] + es], vols, rho)
            - eval_f([spots[0] + es, spots[1] - es], vols, rho)
            - eval_f([spots[0] - es, spots[1] + es], vols, rho)
            + eval_f([spots[0] - es, spots[1] - es], vols, rho))
            / (4.0 * es * es);

        assert!((simd.deltas[0] - fd_d0).abs() < 1e-4 * (1.0 + fd_d0.abs()));
        assert!((simd.deltas[1] - fd_d1).abs() < 1e-4 * (1.0 + fd_d1.abs()));
        assert!((simd.vegas[0] - fd_v0).abs() < 1e-4 * (1.0 + fd_v0.abs()));
        assert!((simd.corr_lower_sensitivities[0] - fd_rho).abs() < 1e-4 * (1.0 + fd_rho.abs()));
        assert!(
            (d2.d2[0][1] - fd_cross).abs() < 5e-3 * (1.0 + fd_cross.abs()),
            "cross-gamma mismatch for {payoff:?}: ad={:.6} fd={:.6}",
            d2.d2[0][1],
            fd_cross
        );
    }
}

#[test]
fn pilot_frozen_allocation_exact_parity_between_adaptive_and_simd_aad() {
    // 1. Multi-asset CEV local-vol adaptive MLQMC -> pilot-frozen allocation -> 8-lane SIMD AAD.
    let gbm_spec = GbmLocalVolMlqmcSpec {
        spots: vec![100.0, 95.0],
        vols: vec![0.24, 0.28],
        dividends: vec![0.01, 0.02],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, 0.4, 0.4, 1.0],
        rate: 0.04,
        maturity: 1.0,
        base_steps: 2,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Cev {
            beta: 0.75,
            floor_ratio: 0.05,
        },
        pre_integrate: true,
    };
    let gbm_payoff = MlqmcPayoff::BasketCall { strike: 98.0 };
    let cfg = MlqmcConfig {
        tolerance: 2e-2,
        max_level: 3,
        initial_max_level: 2,
        replicates: 12,
        initial_log2_points: 4,
        seed: 616,
        ..Default::default()
    };
    let rep = try_price_gbm_mlqmc(&gbm_spec, &gbm_payoff, &cfg).unwrap();
    let frozen = rep.fixed_allocation(&cfg);
    let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&gbm_spec, &gbm_payoff, &frozen).unwrap();
    assert!(
        (simd.price - rep.estimate).abs() < 1e-11,
        "pilot-frozen GBM SIMD price mismatch: {:.12} vs {:.12}",
        simd.price,
        rep.estimate
    );
    assert!(
        (simd.standard_error - rep.standard_error).abs() < 1e-11,
        "pilot-frozen GBM SIMD SE mismatch: {:.12e} vs {:.12e}",
        simd.standard_error,
        rep.standard_error
    );

    // Check CEV Deltas & Correlation sensitivity vs central FD.
    let e = 1e-3;
    let mut sp = gbm_spec.clone();
    sp.spots[0] += e;
    let mut sm = gbm_spec.clone();
    sm.spots[0] -= e;
    let fd_d0 = (try_price_gbm_mlqmc_real(&sp, &gbm_payoff, &frozen).unwrap()
        - try_price_gbm_mlqmc_real(&sm, &gbm_payoff, &frozen).unwrap())
        / (2.0 * e);
    assert!((simd.deltas[0] - fd_d0).abs() < 1e-5 * (1.0 + fd_d0.abs()));

    // 2. Heston adaptive MLQMC -> pilot-frozen allocation -> 8-lane SIMD AAD + digital parity.
    let h_spec = HestonMlqmcSpec::new(100.0, 0.04, 0.01, 1.0, 0.04, 1.8, 0.04, 0.55, -0.65, 4);
    let h_payoff = HestonMlqmcPayoff::EuropeanCall { strike: 100.0 };
    let h_rep = try_price_heston_mlqmc(&h_spec, &h_payoff, &cfg).unwrap();
    let h_frozen = h_rep.fixed_allocation(&cfg);
    let h_simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h_spec, &h_payoff, &h_frozen).unwrap();
    assert!((h_simd.price - h_rep.estimate).abs() < 1e-11);
    assert!((h_simd.standard_error - h_rep.standard_error).abs() < 1e-11);

    // Heston digital call + put parity == payout * df to machine precision.
    let d_call = try_price_heston_mlqmc_real(
        &h_spec,
        &HestonMlqmcPayoff::DigitalCall {
            strike: 100.0,
            payout: 10.0,
        },
        &h_frozen,
    )
    .unwrap();
    let d_put = try_price_heston_mlqmc_real(
        &h_spec,
        &HestonMlqmcPayoff::DigitalPut {
            strike: 100.0,
            payout: 10.0,
        },
        &h_frozen,
    )
    .unwrap();
    assert!(((d_call + d_put) - 10.0 * (-0.04_f64).exp()).abs() < 1e-12);

    // Heston Arithmetic Asian and Down-and-Out Call smoke & finite checks.
    let h_asian = try_price_heston_mlqmc_real(
        &h_spec,
        &HestonMlqmcPayoff::ArithmeticAsianCall { strike: 100.0 },
        &MlqmcFixedAllocation {
            log2_points_per_level: vec![5, 4],
            replicates: 8,
            seed: 44,
            sobol_family: SobolFamily::JoeKuoD6,
            direction_seed: 1,
            scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
        },
    )
    .unwrap();
    let h_bar = try_price_heston_mlqmc_real(
        &h_spec,
        &HestonMlqmcPayoff::DownAndOutCall {
            strike: 100.0,
            barrier: 92.0,
        },
        &MlqmcFixedAllocation {
            log2_points_per_level: vec![6, 5],
            replicates: 8,
            seed: 45,
            sobol_family: SobolFamily::JoeKuoD6,
            direction_seed: 1,
            scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
        },
    )
    .unwrap();
    assert!(h_asian.is_finite() && h_asian > 0.0 && h_asian < h_rep.estimate);
    assert!(h_bar.is_finite() && h_bar > 0.0 && h_bar < h_rep.estimate);
}

#[test]
fn continuous_barrier_1d_and_2d_simd_aad_zero_nan_bleed_vs_fd() {
    // Spot placed close to the barrier so individual 8-lane SIMD chunks mix
    // breached (alive = 0) and surviving (alive > 0) lanes simultaneously.
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![5, 4],
        replicates: 8,
        seed: 333,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };

    // 1. 1D Down-and-Out Call SIMD AAD vs Dual & central FD.
    let spec1 = GbmLocalVolMlqmcSpec::single_asset(
        100.0,
        0.25,
        0.01,
        0.05,
        1.0,
        8,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    let pay1 = MlqmcPayoff::DownAndOutCall {
        strike: 100.0,
        barrier: 92.0,
    };
    let simd1 = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec1, &pay1, &alloc).unwrap();
    let dual1 = try_price_gbm_mlqmc_real(
        &GbmLocalVolMlqmcSpec::single_asset(
            Dual::<2>::variable(100.0, 0),
            Dual::variable(0.25, 1),
            Dual::from_value(0.01),
            Dual::from_value(0.05),
            Dual::from_value(1.0),
            8,
            MlqmcGbmScheme::AntitheticLogMilstein,
        ),
        &MlqmcPayoff::DownAndOutCall {
            strike: Dual::from_value(100.0),
            barrier: Dual::from_value(92.0),
        },
        &alloc,
    )
    .unwrap();
    assert!((simd1.price - dual1.val).abs() < 1e-11);
    assert!((simd1.deltas[0] - dual1.d[0]).abs() < 1e-10);
    assert!((simd1.vegas[0] - dual1.d[1]).abs() < 1e-10);

    // 2. 2-Asset Dual-Name Continuous Knock-Out Barrier SIMD AAD vs Dual & FD.
    let spec2 = GbmLocalVolMlqmcSpec {
        spots: vec![100.0, 100.0],
        vols: vec![0.25, 0.30],
        dividends: vec![0.01, 0.02],
        weights: vec![0.5, 0.5],
        corr: vec![1.0, 0.4, 0.4, 1.0],
        rate: 0.04,
        maturity: 1.0,
        base_steps: 8,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    let pay2 = MlqmcPayoff::TwoAssetContinuousBarrier {
        barriers: [88.0, 86.0],
        is_down: [true, true],
        payoff: TwoAssetBarrierPayoff::BasketCall { strike: 98.0 },
    };
    let simd2 = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec2, &pay2, &alloc).unwrap();
    let e = 1e-3;
    let mut sp = spec2.clone();
    sp.spots[0] += e;
    let mut sm = spec2.clone();
    sm.spots[0] -= e;
    let fd_d0 = (try_price_gbm_mlqmc_real(&sp, &pay2, &alloc).unwrap()
        - try_price_gbm_mlqmc_real(&sm, &pay2, &alloc).unwrap())
        / (2.0 * e);
    let er = 1e-4;
    let mut rp = spec2.clone();
    rp.corr = vec![1.0, 0.4 + er, 0.4 + er, 1.0];
    let mut rm = spec2.clone();
    rm.corr = vec![1.0, 0.4 - er, 0.4 - er, 1.0];
    let fd_rho = (try_price_gbm_mlqmc_real(&rp, &pay2, &alloc).unwrap()
        - try_price_gbm_mlqmc_real(&rm, &pay2, &alloc).unwrap())
        / (2.0 * er);
    assert!((simd2.deltas[0] - fd_d0).abs() < 1e-3 * (1.0 + fd_d0.abs()));
    assert!((simd2.corr_lower_sensitivities[0] - fd_rho).abs() < 1e-3 * (1.0 + fd_rho.abs()));
}

fn bs_call_price(s0: f64, k: f64, r: f64, q: f64, sigma: f64, t: f64) -> f64 {
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    let vol_sqrt_t = sigma * t.sqrt();
    let d1 = ((s0 / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    s0 * df_q * d1.norm_cdf() - k * df_r * d2.norm_cdf()
}

#[test]
fn heston_sigma_v_zero_exact_bs_parity_continuity_and_dsigma_v_ad() {
    let (s0, k_atm, r, q, t) = (100.0, 100.0, 0.04, 0.01, 1.0);
    let (v0, kappa, theta) = (0.09, 1.5, 0.04);
    // Exact deterministic integrated variance int_0^T (theta + (v0 - theta) e^{-kappa u}) du.
    let iv_exact = theta * t + (v0 - theta) * (1.0 - (-kappa * t).exp()) / kappa;
    let sigma_eff = (iv_exact / t).sqrt();
    let bs_exact = bs_call_price(s0, k_atm, r, q, sigma_eff, t);

    let cfg = MlqmcConfig {
        tolerance: 1e-2,
        max_level: 4,
        initial_max_level: 2,
        replicates: 12,
        initial_log2_points: 6,
        max_log2_points: 12,
        seed: 901,
        ..Default::default()
    };
    let payoff_atm = HestonMlqmcPayoff::EuropeanCall { strike: k_atm };

    // 1. Exact BS parity at sigma_v = 0.0 for |rho| = 0.8 and |rho| = 1.0 in both
    // 1-factor Romano-Touzi and 2-factor pathwise modes.
    for rho in [-0.8, 0.8, -1.0, 1.0] {
        for use_pre in [true, false] {
            let mut spec = HestonMlqmcSpec::new(s0, r, q, t, v0, kappa, theta, 0.0, rho, 8);
            spec.use_conditional_pre_integration = use_pre;
            let rep = try_price_heston_mlqmc(&spec, &payoff_atm, &cfg).unwrap();
            let err = (rep.estimate - bs_exact).abs();
            let tol = if rho.abs() == 1.0 { 3e-2 } else { 1.5e-2 };
            assert!(
                err < tol,
                "sigma_v=0 BS parity failed (rho={rho}, pre={use_pre}): got {:.6} vs exact {:.6} (err={err:.3e}, se={:.3e})",
                rep.estimate,
                bs_exact,
                rep.standard_error
            );
        }
    }

    // 2. Smooth continuity across the former 1e-15 threshold (no price jump).
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![5, 4],
        replicates: 8,
        seed: 902,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let k_otm = 110.0;
    let eval_sv = |sv: f64, rho: f64| {
        let spec = HestonMlqmcSpec::new(s0, r, q, t, v0, kappa, theta, sv, rho, 4);
        try_price_heston_mlqmc_real(
            &spec,
            &HestonMlqmcPayoff::EuropeanCall { strike: k_otm },
            &alloc,
        )
        .unwrap()
    };
    let p0 = eval_sv(0.0, -0.8);
    let p_1e15 = eval_sv(1e-15, -0.8);
    let p_above = eval_sv(1.01e-15, -0.8);
    assert!(
        (p0 - p_1e15).abs() < 1e-12 && (p_1e15 - p_above).abs() < 1e-12,
        "discontinuity across sigma_v = 1e-15: p0={p0:.15} p_1e15={p_1e15:.15} p_above={p_above:.15}"
    );

    // 3. Exact non-zero dsigma_v AD sensitivity at sigma_v = 0.0 (Dual, TapeVar, TapeVar8) vs forward FD.
    for rho in [-0.8, 0.8, 1.0] {
        let eps = 1e-4;
        let f0 = eval_sv(0.0, rho);
        let f1 = eval_sv(0.5 * eps, rho);
        let f2 = eval_sv(eps, rho);
        let fd_dsv = (4.0 * f1 - f2 - 3.0 * f0) / eps;

        let dual_spec = HestonMlqmcSpec::new(
            Dual::<1>::from_value(s0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::from_value(t),
            Dual::from_value(v0),
            Dual::from_value(kappa),
            Dual::from_value(theta),
            Dual::variable(0.0, 0),
            Dual::from_value(rho),
            4,
        );
        let dual_out = try_price_heston_mlqmc_real(
            &dual_spec,
            &HestonMlqmcPayoff::EuropeanCall {
                strike: Dual::from_value(k_otm),
            },
            &alloc,
        )
        .unwrap();

        let (tape_val, tape_dsv) = {
            let _g = TapeScope::guard();
            let sv_t = TapeScope::with_active(|tp| tp.input(0.0));
            let t_spec = HestonMlqmcSpec::new(
                TapeVar::from_f64(s0),
                TapeVar::from_f64(r),
                TapeVar::from_f64(q),
                TapeVar::from_f64(t),
                TapeVar::from_f64(v0),
                TapeVar::from_f64(kappa),
                TapeVar::from_f64(theta),
                sv_t,
                TapeVar::from_f64(rho),
                4,
            );
            let out = try_price_heston_mlqmc_real(
                &t_spec,
                &HestonMlqmcPayoff::EuropeanCall {
                    strike: TapeVar::from_f64(k_otm),
                },
                &alloc,
            )
            .unwrap();
            let grad = TapeScope::gradient_from(out);
            (out.val(), grad.gradient(sv_t))
        };

        let simd_rep = try_price_and_greeks_heston_mlqmc_simd_aad(
            &HestonMlqmcSpec::new(s0, r, q, t, v0, kappa, theta, 0.0, rho, 4),
            &HestonMlqmcPayoff::EuropeanCall { strike: k_otm },
            &alloc,
        )
        .unwrap();

        assert!((dual_out.val - f0).abs() < 1e-12);
        assert!((tape_val - f0).abs() < 1e-12);
        assert!((simd_rep.price - f0).abs() < 1e-11);
        assert!(
            fd_dsv.abs() > 1e-2,
            "expected nontrivial dsigma_v at sigma_v=0, rho={rho}, got {fd_dsv:.6}"
        );
        assert!(
            (dual_out.d[0] - tape_dsv).abs() < 1e-10,
            "Dual vs TapeVar dsigma_v mismatch (rho={rho}): {:.12} vs {:.12}",
            dual_out.d[0],
            tape_dsv
        );
        assert!(
            (simd_rep.dsigma_v - dual_out.d[0]).abs() < 1e-10,
            "SIMD AAD vs Dual dsigma_v mismatch (rho={rho}): {:.12} vs {:.12}",
            simd_rep.dsigma_v,
            dual_out.d[0]
        );
        assert!(
            (dual_out.d[0] - fd_dsv).abs() < 5e-4 * (1.0 + fd_dsv.abs()),
            "dsigma_v AD vs FD mismatch at sigma_v=0 (rho={rho}): ad={:.8} fd={:.8}",
            dual_out.d[0],
            fd_dsv
        );
    }

    // 4. Single Smooth-QE step at sigma_v = 0.0 preserves correlated excess return & smooth Dual/Dual2 AD.
    let step_d2 = try_evaluate_smooth_qe_step_real(
        Dual2::<1>::from_value(0.04),
        Dual2::from_value(0.75),
        Dual2::from_value(0.125),
        Dual2::from_value(1.5),
        Dual2::from_value(0.04),
        Dual2::variable(0.0, 0),
        Dual2::from_value(-0.8),
        HestonIntegratedVarRule::ExactMeanSimpson,
    )
    .unwrap();
    assert!(step_d2.next_v.val > 0.0 && (step_d2.next_v.val - 0.04).abs() < 1e-14);
    assert!(step_d2.excess_log_return.val.abs() > 1e-2);
    assert!(step_d2.next_v.d1[0].is_finite() && step_d2.next_v.d1[0].abs() > 1e-3);
    assert!(step_d2.excess_log_return.d1[0].is_finite());
    assert!(step_d2.excess_log_return.d2[0][0].is_finite());
}

#[allow(clippy::too_many_arguments)]
fn exact_margrabe_price(
    s1: f64,
    s2: f64,
    q1: f64,
    q2: f64,
    v1: f64,
    v2: f64,
    rho: f64,
    t: f64,
) -> f64 {
    let f1 = s1 * (-q1 * t).exp();
    let f2 = s2 * (-q2 * t).exp();
    let v_sum = v1 + v2;
    let p1 = v1 / v_sum;
    let p2 = v2 / v_sum;
    let sig_m = v_sum * (p1 * p1 + p2 * p2 - 2.0 * rho * p1 * p2).sqrt();
    let std_dev = sig_m * t.sqrt();
    let d1 = ((f1 / f2).ln() + 0.5 * std_dev * std_dev) / std_dev;
    let d2 = d1 - std_dev;
    f1 * d1.norm_cdf() - f2 * d2.norm_cdf()
}

#[test]
fn tiny_vol_margrabe_exchange_parity_and_ad() {
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![4, 3],
        replicates: 8,
        seed: 903,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let (r, q0, q1, t, rho) = (0.03, 0.01, 0.01, 1.0, 0.35);

    // 1. vols = [1e-15, 2e-15] and [1e-15, 1e-15] across OTM, ATM, and ITM spots:
    // never NaN, never negative, and matches exact analytical Margrabe price.
    for vols in [[1e-15, 2e-15], [1e-15, 1e-15]] {
        for spots in [[100.0, 105.0], [100.0, 100.0], [105.0, 100.0]] {
            let exact = exact_margrabe_price(spots[0], spots[1], q0, q1, vols[0], vols[1], rho, t);

            let spec = GbmLocalVolMlqmcSpec {
                spots: spots.to_vec(),
                vols: vols.to_vec(),
                dividends: vec![q0, q1],
                weights: vec![1.0, 1.0],
                corr: vec![1.0, rho, rho, 1.0],
                rate: r,
                maturity: t,
                base_steps: 2,
                scheme: MlqmcGbmScheme::AntitheticLogMilstein,
                local_vol: MlqmcLocalVol::Constant,
                pre_integrate: true,
            };
            let price =
                try_price_gbm_mlqmc_real(&spec, &MlqmcPayoff::MargrabeExchange, &alloc).unwrap();
            assert!(
                price.is_finite() && price >= 0.0,
                "tiny-vol Margrabe invalid price={price} for vols={vols:?} spots={spots:?}"
            );
            assert!(
                (price - exact).abs() <= 1e-11 * (1.0 + exact.abs()),
                "tiny-vol Margrabe parity mismatch (vols={vols:?}, spots={spots:?}): got {price:.15e} vs exact {exact:.15e}"
            );

            // Forward Dual<2> Deltas stay finite and match 8-lane SIMD AAD.
            let dual_spec = GbmLocalVolMlqmcSpec {
                spots: vec![
                    Dual::<2>::variable(spots[0], 0),
                    Dual::variable(spots[1], 1),
                ],
                vols: vec![Dual::from_value(vols[0]), Dual::from_value(vols[1])],
                dividends: vec![Dual::from_value(q0), Dual::from_value(q1)],
                weights: vec![Dual::from_value(1.0), Dual::from_value(1.0)],
                corr: vec![
                    Dual::from_value(1.0),
                    Dual::from_value(rho),
                    Dual::from_value(rho),
                    Dual::from_value(1.0),
                ],
                rate: Dual::from_value(r),
                maturity: Dual::from_value(t),
                base_steps: 2,
                scheme: MlqmcGbmScheme::AntitheticLogMilstein,
                local_vol: MlqmcLocalVol::Constant,
                pre_integrate: true,
            };
            let dual = try_price_gbm_mlqmc_real(&dual_spec, &MlqmcPayoff::MargrabeExchange, &alloc)
                .unwrap();
            assert!(dual.val.is_finite() && dual.d[0].is_finite() && dual.d[1].is_finite());

            // 8-lane SIMD AAD stays finite and matches primal price & Dual Deltas.
            let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(
                &spec,
                &MlqmcPayoff::MargrabeExchange,
                &alloc,
            )
            .unwrap();
            assert!((simd.price - price).abs() < 1e-11);
            assert!(simd.deltas.iter().all(|v| v.is_finite()));
            assert!(simd.vegas.iter().all(|v| v.is_finite()));
            assert!(simd.corr_lower_sensitivities[0].is_finite());
            if spots[0] != spots[1] {
                let expected_d0 = if spots[0] > spots[1] {
                    (-q0 * t).exp()
                } else {
                    0.0
                };
                let expected_d1 = if spots[0] > spots[1] {
                    -(-q1 * t).exp()
                } else {
                    0.0
                };
                assert!(
                    (dual.d[0] - expected_d0).abs() < 1e-10
                        && (dual.d[1] - expected_d1).abs() < 1e-10,
                    "Dual OTM/ITM Delta mismatch (vols={vols:?}, spots={spots:?}): got {:?} vs [{expected_d0}, {expected_d1}]",
                    dual.d
                );
                assert!(
                    (simd.deltas[0] - dual.d[0]).abs() < 1e-10
                        && (simd.deltas[1] - dual.d[1]).abs() < 1e-10,
                    "SIMD vs Dual Delta mismatch (vols={vols:?}, spots={spots:?}): simd={:?} dual={:?}",
                    simd.deltas,
                    dual.d
                );
            } else {
                assert!(simd.deltas[0] > 0.0 && simd.deltas[0] < 1.0);
                assert!(simd.deltas[1] < 0.0 && simd.deltas[1] > -1.0);
                assert!((simd.deltas[0] - dual.d[0]).abs() < 1e-11);
                assert!((simd.deltas[1] - dual.d[1]).abs() < 1e-11);
            }

            // CEV local-vol path also uses scaled (g0, g1) without NaN or negative prices.
            let mut lv_spec = spec.clone();
            lv_spec.local_vol = MlqmcLocalVol::Cev {
                beta: 0.85,
                floor_ratio: 0.05,
            };
            let lv_price =
                try_price_gbm_mlqmc_real(&lv_spec, &MlqmcPayoff::MargrabeExchange, &alloc).unwrap();
            assert!(lv_price.is_finite() && lv_price >= 0.0);
        }
    }

    // 2. Positive widths remain stochastic even below cash rounding precision.
    for vols in [[1e-25, 2e-25], [1e-25, 1e-25]] {
        for spots in [[100.0, 105.0], [100.0, 100.0], [105.0, 100.0]] {
            let spec = GbmLocalVolMlqmcSpec {
                spots: spots.to_vec(),
                vols: vols.to_vec(),
                dividends: vec![q0, q1],
                weights: vec![1.0, 1.0],
                corr: vec![1.0, rho, rho, 1.0],
                rate: r,
                maturity: t,
                base_steps: 2,
                scheme: MlqmcGbmScheme::AntitheticLogMilstein,
                local_vol: MlqmcLocalVol::Constant,
                pre_integrate: true,
            };
            let expected = (spots[0] * (-q0 * t).exp() - spots[1] * (-q1 * t).exp()).max(0.0);
            let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(
                &spec,
                &MlqmcPayoff::MargrabeExchange,
                &alloc,
            )
            .unwrap();
            assert!(simd.price.is_finite() && (simd.price - expected).abs() < 1e-12);
            assert!(simd.deltas.iter().all(|v| v.is_finite()));
            assert!(simd.vegas.iter().all(|v| v.is_finite()));
            if spots[0] == spots[1] && vols[0] == vols[1] {
                let one = GbmLocalVolMlqmcSpec {
                    base_steps: 1,
                    ..spec
                };
                let exchange = MlqmcPayoff::MargrabeExchange;
                let simd =
                    try_price_and_greeks_gbm_mlqmc_simd_aad(&one, &exchange, &alloc).unwrap();
                let scalar = try_price_gbm_mlqmc_real(&one, &exchange, &alloc).unwrap();
                // With one step the relative shock is integrated out.
                // C = S exp(-qT) phi(0) sqrt(2 (1-rho) T) v + O(v^3).
                let disc = (-q0 * t).exp();
                let slope = spots[0] * disc * ((1. - rho) * t / std::f64::consts::PI).sqrt();
                for price in [simd.price, scalar] {
                    assert!((price / (slope * vols[0]) - 1.).abs() < 1e-13);
                }
                assert!((simd.deltas[0] - 0.5 * disc).abs() < 1e-13);
                assert!((simd.deltas[1] + 0.5 * disc).abs() < 1e-13);
                for vega in simd.vegas {
                    assert!((vega - 0.5 * slope).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn mlqmc_max_replicates_dim_zero_batch8_and_rate_contracts() {
    // 1. MLQMC_MAX_REPLICATES upper cap across MlqmcConfig, MlqmcFixedAllocation, and estimate_rqmc_variance_rate.
    assert!(
        (MlqmcConfig {
            replicates: MLQMC_MAX_REPLICATES,
            ..Default::default()
        })
        .validate()
        .is_ok()
    );
    assert!(matches!(
        (MlqmcConfig {
            replicates: MLQMC_MAX_REPLICATES + 1,
            ..Default::default()
        })
        .validate(),
        Err(MlqmcError::InvalidInput(_))
    ));

    let valid_alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![2],
        replicates: MLQMC_MAX_REPLICATES,
        seed: 1,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    assert!(valid_alloc.validate().is_ok());
    let over_alloc = MlqmcFixedAllocation {
        replicates: MLQMC_MAX_REPLICATES + 1,
        ..valid_alloc
    };
    assert!(matches!(
        over_alloc.validate(),
        Err(MlqmcError::InvalidInput(_))
    ));

    struct DummyEval;
    impl MlqmcLevelEvaluator for DummyEval {
        fn eval_range(
            &mut self,
            _level: usize,
            _replicate: usize,
            _scramble_seed: u32,
            _start_ordinal: u32,
            count: u32,
        ) -> Result<(f64, f64), MlqmcError> {
            Ok((0.0, count as f64))
        }
    }
    let mut dummy = DummyEval;
    assert!(matches!(
        estimate_rqmc_variance_rate(0, 2, 3, MLQMC_MAX_REPLICATES + 1, 1, &mut dummy),
        Err(MlqmcError::InvalidInput(_))
    ));
    assert!(matches!(
        estimate_rqmc_variance_rate(MLQMC_MAX_LEVEL_CAP + 1, 2, 3, 8, 1, &mut dummy),
        Err(MlqmcError::InvalidInput(_))
    ));

    // 2. correlation_matrix_from_lower(0, &[]) returns InvalidInput (not DimensionMismatch 0 vs 0).
    assert!(matches!(
        GbmLocalVolMlqmcSpec::<f64>::correlation_matrix_from_lower(0, &[]),
        Err(MlqmcError::InvalidInput(_))
    ));
    assert_eq!(
        GbmLocalVolMlqmcSpec::<f64>::correlation_matrix_from_lower(1, &[]).unwrap(),
        vec![1.0]
    );

    // 3. sample_increments_batch8 reports accurate context/lengths when only level0_out mismatches.
    let mut tree = HierarchicalSobolTree::try_new(
        2,
        1,
        1,
        1.0,
        SobolFamily::JoeKuoD6,
        1,
        7,
        MlqmcScrambleMode::OwenDigitalNet,
    )
    .unwrap();
    let mut fine_out = vec![F64x8::splat(0.0); 4];
    let mut coarse_out = vec![F64x8::splat(0.0); 2];
    let mut bad_level0 = vec![F64x8::splat(0.0); 3];
    let err = tree
        .sample_increments_batch8(0, 8, &mut fine_out, Some(&mut coarse_out), &mut bad_level0)
        .unwrap_err();
    assert_eq!(
        err,
        MlqmcError::DimensionMismatch {
            expected: 2,
            actual: 3,
            context: "SIMD batch level0_out",
        }
    );

    // 4. Upfront check_dimension in prepare_gbm_market_generic catches oversized d * base_steps.
    let oversized = GbmLocalVolMlqmcSpec {
        spots: vec![100.0; 100],
        vols: vec![0.2; 100],
        dividends: vec![0.0; 100],
        weights: vec![0.01; 100],
        corr: Vec::new(),
        rate: 0.05,
        maturity: 1.0,
        base_steps: 250,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol: MlqmcLocalVol::Constant,
        pre_integrate: true,
    };
    assert!(matches!(
        try_price_gbm_mlqmc(
            &oversized,
            &MlqmcPayoff::BasketCall { strike: 100.0 },
            &MlqmcConfig::default(),
        ),
        Err(MlqmcError::DimensionExceeded {
            required: 25_000,
            max: MAX_SOBOL_DIMENSION
        })
    ));

    // 5. try_estimate_gbm_mlqmc_rates rejects non-finite payoffs instead of returning NaN/Inf.
    let overflow_spec = GbmLocalVolMlqmcSpec::single_asset(
        1e305,
        0.2,
        -20.0,
        0.0,
        1.0,
        2,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    let rate_cfg = MlqmcConfig {
        replicates: 8,
        seed: 19,
        ..Default::default()
    };
    assert!(matches!(
        try_estimate_gbm_mlqmc_rates(
            &overflow_spec,
            &MlqmcPayoff::EuropeanCall { strike: 1.0 },
            1,
            3,
            &rate_cfg,
        ),
        Err(MlqmcError::Numerical(_))
    ));

    // 6. QuantLibBurley mode runs cleanly without allocating unused Owen direction tables.
    let burley_alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![4, 3],
        replicates: 8,
        seed: 77,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::QuantLibBurley,
    };
    let gbm_s = GbmLocalVolMlqmcSpec::single_asset(
        100.0,
        0.2,
        0.0,
        0.05,
        1.0,
        2,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    let gbm_b = try_price_and_greeks_gbm_mlqmc_simd_aad(
        &gbm_s,
        &MlqmcPayoff::EuropeanCall { strike: 100.0 },
        &burley_alloc,
    )
    .unwrap();
    assert!(gbm_b.price.is_finite() && gbm_b.price > 0.0);

    let heston_s = HestonMlqmcSpec::new(100.0, 0.04, 0.01, 1.0, 0.04, 1.8, 0.04, 0.5, -0.6, 2);
    let heston_b = try_price_and_greeks_heston_mlqmc_simd_aad(
        &heston_s,
        &HestonMlqmcPayoff::EuropeanCall { strike: 100.0 },
        &burley_alloc,
    )
    .unwrap();
    assert!(heston_b.price.is_finite() && heston_b.price > 0.0);
}

#[test]
fn correlation_diagonal_ad_lane_rejection_symmetric_storage_and_tape_rollback() {
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![4, 3],
        replicates: 8,
        seed: 55,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let local_vol = MlqmcLocalVol::ParametricSmile {
        skew: -0.2,
        convexity: 0.15,
        basket_coupling: 0.25,
    };

    // 1. Reject nonzero AD derivative lane on correlation diagonal for Dual, Dual2, and TapeVar
    //    (verifying zero TapeScope leaks on error).
    let bad_dual_spec = GbmLocalVolMlqmcSpec {
        spots: vec![Dual::<1>::from_value(100.0), Dual::from_value(102.0)],
        vols: vec![Dual::from_value(0.22), Dual::from_value(0.25)],
        dividends: vec![Dual::from_value(0.01), Dual::from_value(0.015)],
        weights: vec![Dual::from_value(0.5), Dual::from_value(0.5)],
        corr: vec![
            Dual::variable(1.0, 0),
            Dual::from_value(0.4),
            Dual::from_value(0.4),
            Dual::from_value(1.0),
        ],
        rate: Dual::from_value(0.03),
        maturity: Dual::from_value(1.0),
        base_steps: 4,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol,
        pre_integrate: true,
    };
    assert!(matches!(
        try_price_gbm_mlqmc_real(
            &bad_dual_spec,
            &MlqmcPayoff::BasketCall {
                strike: Dual::from_value(100.0)
            },
            &alloc,
        ),
        Err(MlqmcError::InvalidCorrelation(_))
    ));

    let bad_d2_spec = GbmLocalVolMlqmcSpec {
        spots: vec![Dual2::<1>::from_value(100.0), Dual2::from_value(102.0)],
        vols: vec![Dual2::from_value(0.22), Dual2::from_value(0.25)],
        dividends: vec![Dual2::from_value(0.01), Dual2::from_value(0.015)],
        weights: vec![Dual2::from_value(0.5), Dual2::from_value(0.5)],
        corr: vec![
            Dual2::from_value(1.0),
            Dual2::from_value(0.4),
            Dual2::from_value(0.4),
            Dual2::variable(1.0, 0),
        ],
        rate: Dual2::from_value(0.03),
        maturity: Dual2::from_value(1.0),
        base_steps: 4,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol,
        pre_integrate: true,
    };
    assert!(matches!(
        try_price_gbm_mlqmc_real(
            &bad_d2_spec,
            &MlqmcPayoff::BasketCall {
                strike: Dual2::from_value(100.0)
            },
            &alloc,
        ),
        Err(MlqmcError::InvalidCorrelation(_))
    ));

    {
        let _guard = TapeScope::guard();
        let diag_var = TapeScope::with_active(|t| t.input(1.0));
        let len_before = TapeScope::with_active(|t| t.len());
        let bad_tape_spec = GbmLocalVolMlqmcSpec {
            spots: vec![TapeVar::from_f64(100.0), TapeVar::from_f64(102.0)],
            vols: vec![TapeVar::from_f64(0.22), TapeVar::from_f64(0.25)],
            dividends: vec![TapeVar::from_f64(0.01), TapeVar::from_f64(0.015)],
            weights: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
            corr: vec![
                diag_var,
                TapeVar::from_f64(0.4),
                TapeVar::from_f64(0.4),
                TapeVar::from_f64(1.0),
            ],
            rate: TapeVar::from_f64(0.03),
            maturity: TapeVar::from_f64(1.0),
            base_steps: 4,
            scheme: MlqmcGbmScheme::AntitheticLogMilstein,
            local_vol,
            pre_integrate: true,
        };
        assert!(matches!(
            try_price_gbm_mlqmc_real(
                &bad_tape_spec,
                &MlqmcPayoff::BasketCall {
                    strike: TapeVar::from_f64(100.0)
                },
                &alloc,
            ),
            Err(MlqmcError::InvalidCorrelation(_))
        ));
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_before,
            "TapeScope leaked ops on diagonal correlation AD lane rejection"
        );
    }

    // 2. Verify symmetrized corr storage in both Cholesky and cross-coupled ParametricSmile
    //    Milstein: differentiating corr[0,1] alone and corr[1,0] alone must yield identical
    //    half-derivatives whose sum equals both symmetric Dual and central FD.
    let rho = 0.35;
    let make_dual_spec = |c01: Dual<1>, c10: Dual<1>| GbmLocalVolMlqmcSpec {
        spots: vec![Dual::from_value(100.0), Dual::from_value(102.0)],
        vols: vec![Dual::from_value(0.22), Dual::from_value(0.25)],
        dividends: vec![Dual::from_value(0.01), Dual::from_value(0.015)],
        weights: vec![Dual::from_value(0.5), Dual::from_value(0.5)],
        corr: vec![Dual::from_value(1.0), c01, c10, Dual::from_value(1.0)],
        rate: Dual::from_value(0.03),
        maturity: Dual::from_value(1.0),
        base_steps: 4,
        scheme: MlqmcGbmScheme::AntitheticLogMilstein,
        local_vol,
        pre_integrate: true,
    };
    let payoff_d = MlqmcPayoff::BasketCall {
        strike: Dual::from_value(100.0),
    };
    let d_sym = try_price_gbm_mlqmc_real(
        &make_dual_spec(Dual::variable(rho, 0), Dual::variable(rho, 0)),
        &payoff_d,
        &alloc,
    )
    .unwrap();
    let d_upper = try_price_gbm_mlqmc_real(
        &make_dual_spec(Dual::variable(rho, 0), Dual::from_value(rho)),
        &payoff_d,
        &alloc,
    )
    .unwrap();
    let d_lower = try_price_gbm_mlqmc_real(
        &make_dual_spec(Dual::from_value(rho), Dual::variable(rho, 0)),
        &payoff_d,
        &alloc,
    )
    .unwrap();

    let eval_f64 = |r_val: f64| {
        let s = GbmLocalVolMlqmcSpec {
            spots: vec![100.0, 102.0],
            vols: vec![0.22, 0.25],
            dividends: vec![0.01, 0.015],
            weights: vec![0.5, 0.5],
            corr: vec![1.0, r_val, r_val, 1.0],
            rate: 0.03,
            maturity: 1.0,
            base_steps: 4,
            scheme: MlqmcGbmScheme::AntitheticLogMilstein,
            local_vol,
            pre_integrate: true,
        };
        try_price_gbm_mlqmc_real(&s, &MlqmcPayoff::BasketCall { strike: 100.0 }, &alloc).unwrap()
    };
    let h = 1e-5;
    let fd_rho = (eval_f64(rho + h) - eval_f64(rho - h)) / (2.0 * h);

    assert!(
        (d_upper.d[0] - d_lower.d[0]).abs() < 1e-12,
        "corr[0,1] vs corr[1,0] derivative asymmetry: upper={} vs lower={}",
        d_upper.d[0],
        d_lower.d[0]
    );
    assert!(
        (d_upper.d[0] + d_lower.d[0] - d_sym.d[0]).abs() < 1e-12,
        "sum of half-derivatives must equal symmetric dV/drho"
    );
    assert!(
        (d_sym.d[0] - fd_rho).abs() < 1e-6 * (1.0 + fd_rho.abs()),
        "symmetric ParametricSmile dV/drho mismatch: ad={} vs fd={fd_rho}",
        d_sym.d[0]
    );
}

#[test]
fn mlqmc_preserves_residuals_within_and_across_replicates_and_levels() {
    let mut cfg = MlqmcConfig {
        tolerance: 1.,
        max_level: 1,
        replicates: 8,
        initial_log2_points: 1,
        max_log2_points: 1,
        ..Default::default()
    };
    // Four net means are 10^16 and four are 10^16 + 1.
    let mut i = 0;
    let run = |cfg: &_, i: &mut usize| {
        adaptive_mlqmc_with_cost(cfg, |l, _, _| {
            let v = if l > 0 {
                0.
            } else if *i % 4 == 3 {
                1e16 + 2.
            } else {
                1e16
            };
            *i += 1;
            Ok((v, 1.))
        })
    };
    let report = run(&cfg, &mut i).unwrap();
    assert_eq!(report.estimate, 1e16);
    assert!((report.standard_error - 0.5 / 7_f64.sqrt()).abs() < 1e-15);
    cfg.tolerance = 0.1;
    assert_eq!(run(&cfg, &mut i), Err(MlqmcError::SampleLimitExceeded));

    cfg.initial_log2_points = 2;
    cfg.max_log2_points = 2;
    let report = adaptive_mlqmc_with_cost(&cfg, |l, _, i| {
        Ok((
            if l == 0 {
                [1e20, 1., -1e20, 0.][i as usize]
            } else {
                0.
            },
            1.,
        ))
    })
    .unwrap();
    assert_eq!((report.estimate, report.standard_error), (0.25, 0.));
    cfg.max_level = 2;
    let report = adaptive_mlqmc_with_cost(&cfg, |l, _, _| Ok(([1e20, 1., -1e20][l], 1.))).unwrap();
    assert_eq!(report.estimate, 1.);

    // Explicit block sums must also survive successive equal-size doublings.
    struct Blocks;
    impl MlqmcLevelEvaluator for Blocks {
        fn eval_range(
            &mut self,
            _: usize,
            r: usize,
            _: u32,
            start: u32,
            count: u32,
        ) -> Result<(f64, f64), MlqmcError> {
            let leg = if r % 2 == 0 { 1e20 } else { -1e20 };
            Ok((
                match start {
                    0 => leg,
                    2 => 1.,
                    4 => -leg,
                    _ => unreachable!(),
                },
                count as f64,
            ))
        }
    }
    let rates = estimate_rqmc_variance_rate(0, 1, 3, 8, 1, &mut Blocks).unwrap();
    assert_eq!(rates.points[1].mean, 0.25);
    assert_eq!(rates.points[2].mean, 0.125);
    assert_eq!(rates.points[2].standard_error, 0.);
}

#[test]
fn mlqmc_greedy_doubling_is_invariant_to_cost_and_cash_units() {
    for (cash, cost) in [(1., 1.), (1e-100, 1e150), (1e100, 1e-150)] {
        let cfg = MlqmcConfig {
            tolerance: 0.8 * cash,
            max_level: 1,
            replicates: 8,
            initial_log2_points: 1,
            max_log2_points: 2,
            ..Default::default()
        };
        let mut i = 0;
        let result = adaptive_mlqmc_with_cost(&cfg, |l, _, ordinal| {
            let sign = if (i % 4 < 2) == (ordinal < 2) {
                1.
            } else {
                -1.
            };
            i += 1;
            Ok((sign * cash * (l + 1) as f64, cost))
        })
        .unwrap();
        assert_eq!(result.fixed_allocation(&cfg).log2_points_per_level, [1, 2]);
        assert_eq!(i, 48);
    }
}

#[test]
fn mlqmc_averages_large_finite_payouts_on_every_pricing_path() {
    let cfg = MlqmcConfig {
        tolerance: 1.,
        max_level: 1,
        replicates: 8,
        initial_log2_points: 2,
        max_log2_points: 2,
        ..Default::default()
    };
    let cash = 1e308;
    let result =
        adaptive_mlqmc_with_cost(&cfg, |l, _, _| Ok((if l == 0 { cash } else { 0. }, 1.))).unwrap();
    assert_eq!((result.estimate, result.standard_error), (cash, 0.));
    let alloc = result.fixed_allocation(&cfg);
    let mut g = GbmLocalVolMlqmcSpec::single_asset(
        100.,
        0.02,
        0.,
        0.,
        1.,
        2,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    g.pre_integrate = false;
    let p = MlqmcPayoff::BasketDigitalCall {
        strike: 1.,
        payout: cash,
    };
    assert_eq!(try_price_gbm_mlqmc(&g, &p, &cfg).unwrap().estimate, cash);
    assert_eq!(try_price_gbm_mlqmc_real(&g, &p, &alloc).unwrap(), cash);
    let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&g, &p, &alloc).unwrap();
    assert_eq!(
        (simd.price, simd.standard_error, simd.rate_sensitivity),
        (cash, 0., -cash)
    );
    let h = HestonMlqmcSpec::new(100., 0., 0., 1., 0.0004, 1., 0.0004, 0., 0., 2);
    let p = HestonMlqmcPayoff::DigitalCall {
        strike: 1.,
        payout: cash,
    };
    assert_eq!(try_price_heston_mlqmc(&h, &p, &cfg).unwrap().estimate, cash);
    assert_eq!(try_price_heston_mlqmc_real(&h, &p, &alloc).unwrap(), cash);
    let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &p, &alloc).unwrap();
    assert_eq!(
        (simd.price, simd.standard_error, simd.drate),
        (cash, 0., -cash)
    );
}

#[test]
fn mlqmc_tree_handles_extreme_physical_time_units() {
    let tree = |steps, maturity| {
        HierarchicalSobolTree::try_new(
            steps,
            1,
            1,
            maturity,
            SobolFamily::JoeKuoD6,
            1,
            2,
            MlqmcScrambleMode::OwenDigitalNet,
        )
        .unwrap()
    };
    let t = f64::from_bits(1);
    let mut tiny = tree(1, t);
    let dw = tiny.transform_normals(&[0., 1.]).unwrap();
    assert_eq!(dw.fine_dw, [t.sqrt() * 0.5, -t.sqrt() * 0.5]);
    let mut large = tree(2, f64::MAX);
    let dw = large.transform_normals(&[1., 0., 0., 0.]).unwrap();
    for &step in dw.fine_dw {
        assert!((step / f64::MAX.sqrt() - 0.25).abs() < 1e-15);
    }
}

#[test]
fn subnormal_horizons_preserve_every_uniform_bridge_loading() {
    // Brownian scaling gives W(T u) = sqrt(T) W(u) in distribution.
    // The triangular factorization uses the same normals at every scale.
    for steps in [2, 3, 7] {
        let tree = |time| {
            HierarchicalSobolTree::try_new(
                steps,
                2,
                2,
                time,
                SobolFamily::JoeKuoD6,
                1,
                7,
                MlqmcScrambleMode::OwenDigitalNet,
            )
            .unwrap()
        };
        let mut unit = tree(1.);
        for t in [f64::from_bits(1), f64::from_bits(5), f64::from_bits(23)] {
            let mut scaled = tree(t);
            let mut z = vec![0.; unit.dimension()];
            for j in 0..z.len() {
                z[j] = 1.;
                let a = unit.transform_normals(&z).unwrap();
                let b = scaled.transform_normals(&z).unwrap();
                for (u, s) in [
                    (a.level0_dw, b.level0_dw),
                    (a.coarse_dw.unwrap(), b.coarse_dw.unwrap()),
                    (a.fine_dw, b.fine_dw),
                ] {
                    for (&x, &y) in u.iter().zip(s) {
                        assert!((y / t.sqrt() - x).abs() < 2e-15);
                    }
                }
                z[j] = 0.;
            }
        }
    }
}

#[test]
fn invalid_simd_batch_leaves_outputs_unchanged() {
    let mut tree = HierarchicalSobolTree::try_new(
        1,
        1,
        1,
        1.,
        SobolFamily::JoeKuoD6,
        1,
        7,
        MlqmcScrambleMode::OwenDigitalNet,
    )
    .unwrap();
    let value = F64x8::splat(1.);
    let mut fine = [value; 2];
    let mut coarse = [value];
    let mut base = [value];
    for (ordinal, lanes) in [(0, 9), (u32::MAX - 1, 2)] {
        let result =
            tree.sample_increments_batch8(ordinal, lanes, &mut fine, Some(&mut coarse), &mut base);
        assert!(result.is_err());
        assert_eq!((fine, coarse, base), ([value; 2], [value], [value]));
    }
    tree.sample_increments_batch8(u32::MAX - 1, 1, &mut fine, Some(&mut coarse), &mut base)
        .unwrap();
    let last = tree.sample_increments_at(u32::MAX - 1).unwrap();
    assert_eq!(fine[0][0], last.fine_dw[0]);
    assert!(fine[0].to_array()[1..].iter().all(|&x| x == 0.));
    let mut unrefined = HierarchicalSobolTree::try_new(
        1,
        0,
        1,
        1.,
        SobolFamily::JoeKuoD6,
        1,
        7,
        MlqmcScrambleMode::OwenDigitalNet,
    )
    .unwrap();
    let mut out = [value];
    assert!(matches!(
        unrefined.sample_increments_batch8(0, 1, &mut out, Some(&mut coarse), &mut base),
        Err(MlqmcError::DimensionMismatch {
            expected: 0,
            actual: 1,
            ..
        })
    ));
    assert_eq!(out, [value]);
}

#[test]
fn mlqmc_unobserved_log_slopes_are_distinct_from_zero_rates() {
    // At one exact base step the entire European payoff is preintegrated.
    let spec = GbmLocalVolMlqmcSpec::single_asset(
        100.,
        0.2,
        0.,
        0.03,
        1.,
        1,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    let cfg = MlqmcConfig {
        replicates: 8,
        ..Default::default()
    };
    let p = MlqmcPayoff::EuropeanCall { strike: 100. };
    for max in [1, 3] {
        let r = try_estimate_gbm_mlqmc_rates(&spec, &p, max, 2, &cfg).unwrap();
        assert_eq!(r.levels.len(), max + 1);
        for (i, l) in r.levels.iter().enumerate() {
            let cost = if i == 0 { 1 } else { 5 << (i - 1) };
            assert_eq!(l.cost_per_sample, cost as f64);
            assert_eq!((l.sample_variance, l.standard_error), (0., 0.));
            if i > 0 {
                assert_eq!(l.mean, 0.);
            }
        }
        assert!(r.alpha.is_nan() && r.beta.is_nan());
        if max == 1 {
            assert!(r.gamma.is_nan());
        } else {
            assert!((r.gamma - 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn required_mlqmc_dimensions_are_checked_before_sampling() {
    // At 2 * 2^14 steps the last level exceeds the net. Earlier
    // evaluations would hit an overflowing discount first.
    let mut spec = GbmLocalVolMlqmcSpec::single_asset(
        100.,
        0.2,
        0.,
        -1000.,
        1.,
        2,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    let p = MlqmcPayoff::EuropeanCall { strike: 100. };
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![0; 15],
        replicates: 1,
        seed: 1,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let mut cfg = MlqmcConfig {
        replicates: 8,
        initial_log2_points: 1,
        max_log2_points: 1,
        tolerance: 1000.,
        initial_max_level: 14,
        max_level: 14,
        ..Default::default()
    };
    let err = MlqmcError::DimensionExceeded {
        required: 32768,
        max: MAX_SOBOL_DIMENSION,
    };
    assert_eq!(
        try_price_gbm_mlqmc_real(&spec, &p, &alloc).unwrap_err(),
        err
    );
    assert_eq!(
        try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &p, &alloc).unwrap_err(),
        err
    );
    assert_eq!(
        try_estimate_gbm_mlqmc_rates(&spec, &p, 14, 1, &cfg).unwrap_err(),
        err
    );
    assert_eq!(try_price_gbm_mlqmc(&spec, &p, &cfg).unwrap_err(), err);
    let mut h = HestonMlqmcSpec::new(100., -1000., 0., 1., 0.04, 1., 0.04, 0.2, 0.5, 2);
    let hp = HestonMlqmcPayoff::EuropeanCall { strike: 100. };
    assert_eq!(
        try_price_heston_mlqmc_real(&h, &hp, &alloc).unwrap_err(),
        err
    );
    assert_eq!(try_price_heston_mlqmc(&h, &hp, &cfg).unwrap_err(), err);

    // A cap above the supported dimension can be harmless if the
    // estimator meets both targets before it needs that refinement.
    cfg.initial_max_level = 1;
    spec.rate = 0.;
    h.rate = 0.;
    assert!(try_price_heston_mlqmc(&h, &hp, &cfg).unwrap().tolerance_met);
    let r = try_price_gbm_mlqmc(&spec, &p, &cfg).unwrap();
    assert!(r.tolerance_met);
    assert_eq!(r.levels.len(), 2);
}

#[test]
fn qe_rejects_nonpositive_moment_denominators_on_either_active_branch() {
    let rule = HestonIntegratedVarRule::Trapezoidal;
    let rel_eq = |a: f64, b: f64, tol: f64| (a - b).abs() <= tol * (1.0 + b.abs());

    // 1. Active-branch moment denominator boundary in f64, Dual2<1>, and TapeVar
    //    (with zero-leak TapeScope rollback on gap = -1e-13).
    for gap in [1e-13, -1e-13] {
        // Pure exponential branch, psi=2, 1−A/beta=gap.
        let loss = 1. - (-20_f64).exp();
        let sigma_e = 12. - (144. - (1. - gap) * 320. / (3. * loss)).sqrt();
        let v_e = sigma_e * sigma_e * loss / 40.;
        let exp = try_evaluate_smooth_qe_step_real(v_e, -1., 1., 10., v_e, sigma_e, 1., rule);

        // Pure quadratic branch. With kappa=32 and sigma=7 the
        // normalizer is 1−(17−7/4)*7/(64*(1+sqrt(1−psi/2))).
        let root = 106.75 / (64. * (1. - gap)) - 1.;
        let v_q = 49. / (128. * (1. - root * root));
        let quad = try_evaluate_smooth_qe_step_real(v_q, 0., 1., 32., v_q, 7., 1., rule);

        let c = Dual2::<1>::from_value;
        let exp_d2 = try_evaluate_smooth_qe_step_real(
            c(v_e),
            c(-1.),
            c(1.),
            c(10.),
            c(v_e),
            Dual2::variable(sigma_e, 0),
            c(1.),
            rule,
        );
        let quad_d2 = try_evaluate_smooth_qe_step_real(
            c(v_q),
            c(0.),
            c(1.),
            c(32.),
            c(v_q),
            Dual2::variable(7., 0),
            c(1.),
            rule,
        );

        if gap > 0. {
            // Active exponential branch: primal, Dual2<1>, and TapeVar.
            let r = exp.unwrap();
            assert_eq!(r.blend_weight, 1.);
            assert_eq!(r.next_v, 0.);
            // At the zero atom recover the denominator from 1/M(A).
            let y = r.excess_log_return.exp();
            let den_e = 2. * y / (3. - y);
            assert!((den_e - gap).abs() < 2e-15);

            let rd = exp_d2.unwrap();
            assert!(rd.excess_log_return.all_lanes_finite());
            assert!(rd.next_v.all_lanes_finite());
            assert!(rel_eq(rd.excess_log_return.val, r.excess_log_return, 1e-14));
            assert_eq!(rd.next_v.val, 0.);
            assert_eq!(rd.next_v.d1[0], 0.);
            assert_eq!(rd.next_v.d2[0][0], 0.);

            // Closed-form d1/d2 of excess_exp = ln(D) - ln(N) wrt sigma_v.
            let t2 = loss / 20.;
            let rel_d1 = -3. * v_e / (sigma_e * sigma_e) + 3. * t2 - 0.25 * t2 * sigma_e;
            let rel_d2 = 6. * v_e / (sigma_e * sigma_e * sigma_e) - 0.25 * t2;
            let d_d1 = -rel_d1;
            let d_d2 = -rel_d2;
            let n = den_e + (6. / sigma_e - 0.25) * v_e;
            let n_d1 = d_d1 - 6. * v_e / (sigma_e * sigma_e);
            let n_d2 = d_d2 + 12. * v_e / (sigma_e * sigma_e * sigma_e);
            let exp_d1_ref = d_d1 / den_e - n_d1 / n;
            let exp_d2_ref =
                (d_d2 * den_e - d_d1 * d_d1) / (den_e * den_e) - (n_d2 * n - n_d1 * n_d1) / (n * n);
            assert!(
                rel_eq(rd.excess_log_return.d1[0], exp_d1_ref, 1e-11),
                "exp d1 mismatch: ad={} ref={}",
                rd.excess_log_return.d1[0],
                exp_d1_ref
            );
            assert!(
                rel_eq(rd.excess_log_return.d2[0][0], exp_d2_ref, 1e-11),
                "exp d2 mismatch: ad={} ref={}",
                rd.excess_log_return.d2[0][0],
                exp_d2_ref
            );

            let (tv_exp, tg_exp) = TapeScope::value_and_gradient(&[sigma_e], |x| {
                let tv = TapeVar::from_f64;
                try_evaluate_smooth_qe_step_real(
                    tv(v_e),
                    tv(-1.),
                    tv(1.),
                    tv(10.),
                    tv(v_e),
                    x[0],
                    tv(1.),
                    rule,
                )
                .unwrap()
                .excess_log_return
            });
            assert!(tv_exp.is_finite() && tg_exp[0].is_finite());
            assert!(rel_eq(tv_exp, r.excess_log_return, 1e-14));
            assert!(rel_eq(tg_exp[0], rd.excess_log_return.d1[0], 1e-12));

            // Active quadratic branch: primal, Dual2<1>, and TapeVar.
            let r = quad.unwrap();
            assert_eq!(r.blend_weight, 0.);
            assert!(r.excess_log_return.is_finite() && r.excess_log_return < 0.);

            let rd = quad_d2.unwrap();
            assert!(rd.excess_log_return.all_lanes_finite());
            assert!(rd.next_v.all_lanes_finite());
            assert!(rel_eq(rd.excess_log_return.val, r.excess_log_return, 1e-14));
            assert!(rel_eq(rd.next_v.val, r.next_v, 1e-14));

            // Closed-form d1/d2 of next_v = v*r and excess_quad = -B/D + 0.5*ln(D)
            // wrt sigma_v at s = 7, z_v = 0.
            let s = 7.;
            let t2 = 1. / 64.;
            let r0 = (1. - 0.5 * s * s * t2 / v_q).sqrt();
            let r_d1 = -s * t2 / (2. * v_q * r0);
            let r_d2 = -t2 / (2. * v_q * r0 * r0 * r0);
            assert!(rel_eq(rd.next_v.d1[0], v_q * r_d1, 1e-12));
            assert!(rel_eq(rd.next_v.d2[0][0], v_q * r_d2, 1e-12));

            let q = 1. + r0;
            let p = (17. - 0.25 * s) * s * t2;
            let p_d1 = (17. - 0.5 * s) * t2;
            let p_d2 = -0.5 * t2;
            let h2 = p / q;
            let h2_d1 = (p_d1 * q - p * r_d1) / (q * q);
            let h2_d2 = (p_d2 - 2. * h2_d1 * r_d1 - h2 * r_d2) / q;
            let d_d1 = -h2_d1;
            let d_d2 = -h2_d2;

            let u_lin = 1. - s / 32.;
            let u = u_lin * u_lin;
            let u_d1 = -u_lin / 16.;
            let u_d2 = 1. / 512.;
            let w = r0 / q;
            let w_d1 = r_d1 / (q * q);
            let w_d2 = (r_d2 * q - 2. * r_d1 * r_d1) / (q * q * q);
            let b = v_q * u * w;
            let b_d1 = v_q * (u_d1 * w + u * w_d1);
            let b_d2 = v_q * (u_d2 * w + 2. * u_d1 * w_d1 + u * w_d2);
            // Recover exact primal denominator from excess_quad = -B/D + 0.5*ln(D).
            let mut den_q = -b / (r.excess_log_return - 0.5 * gap.ln());
            den_q -= (-b / den_q + 0.5 * den_q.ln() - r.excess_log_return)
                / (b / (den_q * den_q) + 0.5 / den_q);
            assert!((den_q - gap).abs() < 2e-15);

            let quad_d1_ref = -(b_d1 * den_q - b * d_d1) / (den_q * den_q) + 0.5 * d_d1 / den_q;
            let quad_d2_ref =
                -(b_d2 / den_q - 2. * b_d1 * d_d1 / (den_q * den_q) - b * d_d2 / (den_q * den_q)
                    + 2. * b * d_d1 * d_d1 / (den_q * den_q * den_q))
                    + 0.5 * (d_d2 * den_q - d_d1 * d_d1) / (den_q * den_q);
            assert!(
                rel_eq(rd.excess_log_return.d1[0], quad_d1_ref, 1e-11),
                "quad d1 mismatch: ad={} ref={}",
                rd.excess_log_return.d1[0],
                quad_d1_ref
            );
            assert!(
                rel_eq(rd.excess_log_return.d2[0][0], quad_d2_ref, 1e-11),
                "quad d2 mismatch: ad={} ref={}",
                rd.excess_log_return.d2[0][0],
                quad_d2_ref
            );

            let (tv_quad, tg_quad) = TapeScope::value_and_gradient(&[7.], |x| {
                let tv = TapeVar::from_f64;
                try_evaluate_smooth_qe_step_real(
                    tv(v_q),
                    tv(0.),
                    tv(1.),
                    tv(32.),
                    tv(v_q),
                    x[0],
                    tv(1.),
                    rule,
                )
                .unwrap()
                .excess_log_return
            });
            assert!(tv_quad.is_finite() && tg_quad[0].is_finite());
            assert!(rel_eq(tv_quad, r.excess_log_return, 1e-14));
            assert!(rel_eq(tg_quad[0], rd.excess_log_return.d1[0], 1e-12));
        } else {
            assert!(matches!(exp, Err(MlqmcError::Numerical(_))));
            assert!(matches!(quad, Err(MlqmcError::Numerical(_))));
            assert!(matches!(exp_d2, Err(MlqmcError::Numerical(_))));
            assert!(matches!(quad_d2, Err(MlqmcError::Numerical(_))));

            // Verify zero-leak TapeScope rollback on both active-branch failures.
            let _guard = TapeScope::guard();
            let sig_e_t = TapeScope::with_active(|t| t.input(sigma_e));
            let sig_q_t = TapeScope::with_active(|t| t.input(7.));
            let sentinel = sig_e_t * sig_e_t + sig_q_t * sig_q_t;
            let mark = TapeScope::with_active(|t| {
                t.set_mark();
                t.mark()
            });
            assert_eq!(TapeScope::with_active(|t| t.len()), mark);

            let tv = TapeVar::from_f64;
            let exp_t = try_evaluate_smooth_qe_step_real(
                tv(v_e),
                tv(-1.),
                tv(1.),
                tv(10.),
                tv(v_e),
                sig_e_t,
                tv(1.),
                rule,
            );
            assert!(matches!(exp_t, Err(MlqmcError::Numerical(_))));
            assert_eq!(TapeScope::with_active(|t| t.len()), mark);
            assert_eq!(TapeScope::with_active(|t| t.mark()), mark);

            let quad_t = try_evaluate_smooth_qe_step_real(
                tv(v_q),
                tv(0.),
                tv(1.),
                tv(32.),
                tv(v_q),
                sig_q_t,
                tv(1.),
                rule,
            );
            assert!(matches!(quad_t, Err(MlqmcError::Numerical(_))));
            assert_eq!(TapeScope::with_active(|t| t.len()), mark);
            assert_eq!(TapeScope::with_active(|t| t.mark()), mark);

            let grad = TapeScope::gradient_from(sentinel);
            assert!((grad.gradient(sig_e_t) - 2. * sigma_e).abs() < 1e-13);
            assert!((grad.gradient(sig_q_t) - 14.).abs() < 1e-13);
        }
    }

    // 2. Inactive-branch den_*_raw <= 0 AD safety checks in Dual2<1> and TapeVar
    //    (matching central FD on the active branch).
    let check_inactive_branch_ad = |label: &str,
                                    v: f64,
                                    z_v: f64,
                                    kappa: f64,
                                    sigma: f64,
                                    rho: f64,
                                    expected_psi: f64,
                                    expected_w: f64| {
        let primal =
            try_evaluate_smooth_qe_step_real(v, z_v, 1., kappa, v, sigma, rho, rule).expect(label);
        assert!((primal.psi - expected_psi).abs() < 1e-13, "{label}");
        assert_eq!(primal.blend_weight, expected_w, "{label}");

        let c = Dual2::<1>::from_value;
        let d2 = try_evaluate_smooth_qe_step_real(
            c(v),
            c(z_v),
            c(1.),
            c(kappa),
            c(v),
            Dual2::variable(sigma, 0),
            c(rho),
            rule,
        )
        .expect(label);
        assert!(d2.excess_log_return.all_lanes_finite(), "{label}");
        assert!(d2.next_v.all_lanes_finite(), "{label}");
        assert!(rel_eq(
            d2.excess_log_return.val,
            primal.excess_log_return,
            1e-14
        ));
        assert!(rel_eq(d2.next_v.val, primal.next_v, 1e-14));

        let h = 1e-5;
        let up = try_evaluate_smooth_qe_step_real(v, z_v, 1., kappa, v, sigma + h, rho, rule)
            .expect(label);
        let dn = try_evaluate_smooth_qe_step_real(v, z_v, 1., kappa, v, sigma - h, rho, rule)
            .expect(label);
        for (field, jet, f0, fp, fm) in [
            (
                "excess_log_return",
                d2.excess_log_return,
                primal.excess_log_return,
                up.excess_log_return,
                dn.excess_log_return,
            ),
            ("next_v", d2.next_v, primal.next_v, up.next_v, dn.next_v),
        ] {
            let fd1 = (fp - fm) / (2. * h);
            let fd2 = (fp - 2. * f0 + fm) / (h * h);
            assert!(
                rel_eq(jet.d1[0], fd1, 1e-6),
                "{label} {field} d1 mismatch: ad={} fd={}",
                jet.d1[0],
                fd1
            );
            assert!(
                rel_eq(jet.d2[0][0], fd2, 1e-4),
                "{label} {field} d2 mismatch: ad={} fd={}",
                jet.d2[0][0],
                fd2
            );
        }

        let (tv_ex, tg_ex) = TapeScope::value_and_gradient(&[sigma], |x| {
            let tv = TapeVar::from_f64;
            try_evaluate_smooth_qe_step_real(
                tv(v),
                tv(z_v),
                tv(1.),
                tv(kappa),
                tv(v),
                x[0],
                tv(rho),
                rule,
            )
            .unwrap()
            .excess_log_return
        });
        assert!(tv_ex.is_finite() && tg_ex[0].is_finite(), "{label}");
        assert!(rel_eq(tv_ex, primal.excess_log_return, 1e-14), "{label}");
        assert!(
            rel_eq(tg_ex[0], d2.excess_log_return.d1[0], 1e-12),
            "{label} TapeVar excess_log_return grad mismatch: {} vs {}",
            tg_ex[0],
            d2.excess_log_return.d1[0]
        );

        let (tv_nv, tg_nv) = TapeScope::value_and_gradient(&[sigma], |x| {
            let tv = TapeVar::from_f64;
            try_evaluate_smooth_qe_step_real(
                tv(v),
                tv(z_v),
                tv(1.),
                tv(kappa),
                tv(v),
                x[0],
                tv(rho),
                rule,
            )
            .unwrap()
            .next_v
        });
        assert!(tv_nv.is_finite() && tg_nv[0].is_finite(), "{label}");
        assert!(rel_eq(tv_nv, primal.next_v, 1e-14), "{label}");
        assert!(
            rel_eq(tg_nv[0], d2.next_v.d1[0], 1e-12),
            "{label} TapeVar next_v grad mismatch: {} vs {}",
            tg_nv[0],
            d2.next_v.d1[0]
        );
    };

    // 2a. psi = 2.0 (>= 1.8, active exponential branch with den_e_raw > 0) while
    //     inactive quadratic denominator den_q_raw < 0 (select_ge_zero guard at heston_qe.rs:300).
    let (kappa_a, sigma_a, rho_a) = (10., 6., 0.9);
    let t2_a = (1. - (-2. * kappa_a).exp()) / (2. * kappa_a);
    let v_a = 0.5 * sigma_a * sigma_a * t2_a;
    let a_sigma_a = rho_a * (1. + 0.5 * kappa_a - 0.25 * rho_a * sigma_a);
    let den_e_raw_a = 1. - (a_sigma_a / sigma_a) * 0.5 * v_a * (2. + 1.);
    let den_q_raw_a = 1. - a_sigma_a * sigma_a * t2_a / (1. + (1. - 0.5 * 1.9_f64).sqrt());
    assert!(den_e_raw_a > 0.05 && den_q_raw_a < -0.02);
    check_inactive_branch_ad(
        "psi=2.0 inactive den_q_raw<0",
        v_a,
        1.,
        kappa_a,
        sigma_a,
        rho_a,
        2.,
        1.,
    );

    // 2b. psi = 1.0 (<= 1.2, active quadratic branch with den_q_raw > 0) while
    //     inactive exponential denominator den_e_raw < 0.
    let (kappa_b, sigma_b, rho_b) = (20., 6., 0.9);
    let t2_b = (1. - (-2. * kappa_b).exp()) / (2. * kappa_b);
    let v_b = sigma_b * sigma_b * t2_b;
    let a_sigma_b = rho_b * (1. + 0.5 * kappa_b - 0.25 * rho_b * sigma_b);
    let den_q_raw_b = 1. - a_sigma_b * sigma_b * t2_b / (1. + 0.5_f64.sqrt());
    let den_e_raw_b = 1. - (a_sigma_b / sigma_b) * 0.5 * v_b * (1.1 + 1.);
    assert!(den_q_raw_b > 0.2 && den_e_raw_b < -0.3);
    check_inactive_branch_ad(
        "psi=1.0 inactive den_e_raw<0",
        v_b,
        0.5,
        kappa_b,
        sigma_b,
        rho_b,
        1.,
        0.,
    );

    // 2c. 8-lane SIMD TapeVar8 mixed batch directly exercising heston_qe.rs:341
    //     (some lanes psi > 1.2 with den_e_raw > 0, other lanes psi <= 1.2 with den_e_raw <= 0).
    let mut mixed_spec = HestonMlqmcSpec::new(100., 0.02, 0., 2., 1.3, 0.5, 0.3, 1.4, 0.95, 2);
    mixed_spec.integrated_var_rule = rule;
    mixed_spec.antithetic_fine_pair = false;
    let payoff = HestonMlqmcPayoff::EuropeanCall { strike: 100. };
    let alloc = MlqmcFixedAllocation {
        log2_points_per_level: vec![3],
        replicates: 1,
        seed: 7,
        sobol_family: SobolFamily::JoeKuoD6,
        direction_seed: 1,
        scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
    };
    let mut tree = HierarchicalSobolTree::try_new(
        2,
        0,
        1,
        1.,
        alloc.sobol_family,
        alloc.direction_seed,
        derive_mlqmc_scramble_seed(alloc.seed, 0, 0),
        alloc.scramble_mode,
    )
    .unwrap();
    let (mut saw_active_exp, mut saw_inactive_neg_den_e) = (false, false);
    let decay = (-0.5_f64).exp();
    let loss1 = 1. - decay;
    let decay_int = loss1 / 0.5;
    let a_sigma_m = 0.95 * (1. + 0.5 * 0.5 - 0.25 * 0.95 * 1.4);
    for ordinal in 0..8_u32 {
        let inc = tree.sample_increments_at(ordinal).unwrap();
        let z0 = inc.fine_dw[0] * 2_f64.sqrt();
        let s0 = try_evaluate_smooth_qe_step_real(1.3, z0, 1., 0.5, 0.3, 1.4, 0.95, rule).unwrap();
        let v1 = s0.next_v;
        let m1 = v1 * decay + 0.3 * loss1;
        let t2_1 = decay_int * (0.5 + 0.5 * v1 * decay / m1);
        let psi1 = 1.4 * 1.4 * t2_1 / m1;
        let den_e1 = 1. - (a_sigma_m / 1.4) * 0.5 * m1 * (psi1.max(1.1) + 1.);
        if psi1 > 1.2 && den_e1 > 0. {
            saw_active_exp = true;
        }
        if psi1 <= 1.2 && den_e1 <= 0. {
            saw_inactive_neg_den_e = true;
        }
    }
    assert!(
        saw_active_exp && saw_inactive_neg_den_e,
        "expected mixed 8-lane SIMD chunk with both active exp (den_e>0) and inactive exp (den_e<=0)"
    );

    let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&mixed_spec, &payoff, &alloc).unwrap();
    let (tape_val, tape_grad) = TapeScope::value_and_gradient(
        &[
            mixed_spec.spot,
            mixed_spec.v0,
            mixed_spec.kappa,
            mixed_spec.theta,
            mixed_spec.sigma_v,
            mixed_spec.rho,
        ],
        |x| {
            let tv = TapeVar::from_f64;
            let mut ts = HestonMlqmcSpec::new(
                x[0],
                tv(mixed_spec.rate),
                tv(mixed_spec.dividend),
                tv(mixed_spec.maturity),
                x[1],
                x[2],
                x[3],
                x[4],
                x[5],
                mixed_spec.base_steps,
            );
            ts.integrated_var_rule = rule;
            ts.antithetic_fine_pair = false;
            try_price_heston_mlqmc_real(
                &ts,
                &HestonMlqmcPayoff::EuropeanCall { strike: tv(100.) },
                &alloc,
            )
            .unwrap()
        },
    );
    assert!(rel_eq(simd.price, tape_val, 1e-12));
    for (name, sg, tg) in [
        ("delta", simd.delta, tape_grad[0]),
        ("dv0", simd.dv0, tape_grad[1]),
        ("dkappa", simd.dkappa, tape_grad[2]),
        ("dtheta", simd.dtheta, tape_grad[3]),
        ("dsigma_v", simd.dsigma_v, tape_grad[4]),
        ("drho", simd.drho, tape_grad[5]),
    ] {
        assert!(sg.is_finite() && tg.is_finite(), "{name}");
        assert!(
            rel_eq(sg, tg, 1e-11),
            "{name} SIMD vs TapeVar: {sg} vs {tg}"
        );
    }
}

#[test]
fn heston_sampled_digital_and_cash_payoffs_use_the_same_unrounded_return() {
    let a = single_step_allocation();
    let e = 1e-30;
    for s in [1e-60, 100., 1e60] {
        let mut h = HestonMlqmcSpec::new(s, 0., 0., 1., e * e, 1., e * e, 0., 1., 1);
        // Perfect correlation leaves only the first Sobol coordinate.
        // Every sampled shock is nonzero. The two digitals partition the paths.
        let first = |d| projected_sample_average(&a, d, |z| z[0].max(0.));
        for pre in [true, false] {
            h.use_conditional_pre_integration = pre;
            let price = |p| try_price_heston_mlqmc_real(&h, &p, &a).unwrap();
            let call = price(HestonMlqmcPayoff::EuropeanCall { strike: s });
            let c = price(HestonMlqmcPayoff::DigitalCall {
                strike: s,
                payout: 1.,
            });
            let p = price(HestonMlqmcPayoff::DigitalPut {
                strike: s,
                payout: 1.,
            });
            assert_eq!(c + p, 1.);
            assert!((call / (s * e) - first(if pre { 1 } else { 2 })).abs() < 2e-14);
            let avg = price(HestonMlqmcPayoff::ArithmeticAsianCall { strike: s });
            let far = price(HestonMlqmcPayoff::DownAndOutCall {
                strike: s,
                barrier: 0.1 * s,
            });
            assert!((avg / (s * e) - 0.5 * first(2)).abs() < 2e-14);
            assert!((far / (s * e) - first(2)).abs() < 2e-14);
        }
        // With zero correlation the stock is driven by the second normal.
        h.rho = 0.;
        let payoff = HestonMlqmcPayoff::EuropeanCall { strike: s };
        let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &payoff, &a).unwrap();
        let limit = projected_sample_average(&a, 2, |z| z[1].max(0.));
        assert!((simd.price / (s * e) - limit).abs() < 2e-14);
        let exercised = projected_sample_average(&a, 2, |z| f64::from(z[1] > 0.));
        assert!((simd.delta - exercised).abs() < 2e-14);
        assert!(((simd.dv0 + simd.dtheta) * 2. * e / s - limit).abs() < 2e-14);
    }
}

#[test]
fn smooth_qe_uses_a_finite_integrated_variance_when_endpoint_sum_overflows() {
    for rule in [
        HestonIntegratedVarRule::ExactMeanSimpson,
        HestonIntegratedVarRule::Trapezoidal,
    ] {
        // V is deterministic and constant. The integrated variance is V dt.
        for dt in [1e-306, 1e-308, f64::from_bits(1)] {
            let step = try_evaluate_smooth_qe_step_real(1e308, 0., dt, 1e308, 1e308, 0., 0., rule)
                .unwrap();
            assert!((step.orthogonal_integrated_var / (1e308 * dt) - 1.).abs() < 3e-15);
            assert!((step.next_v / 1e308 - 1.).abs() < 2e-15);
        }
    }
}

#[test]
fn sampled_milstein_paths_resolve_small_moves_in_both_coordinates() {
    let alloc = single_step_allocation();
    let e = 1e-30;
    let s = 100.;
    let expected = projected_sample_average(&alloc, 1, |z| z[0].max(0.));
    let exercised = projected_sample_average(&alloc, 1, |z| f64::from(z[0] > 0.));
    for scheme in [
        MlqmcGbmScheme::AntitheticLogMilstein,
        MlqmcGbmScheme::AntitheticMilstein,
    ] {
        let mut spec = GbmLocalVolMlqmcSpec::single_asset(s, e, 0., 0., 1., 1, scheme);
        spec.pre_integrate = false;
        let price = |p| try_price_gbm_mlqmc_real(&spec, &p, &alloc).unwrap();
        let p = MlqmcPayoff::EuropeanCall { strike: s };
        let simd = try_price_and_greeks_gbm_mlqmc_simd_aad(&spec, &p, &alloc).unwrap();
        assert!((simd.price / (s * e) - expected).abs() < 2e-14);
        assert!((simd.deltas[0] - exercised).abs() < 2e-14);
        assert!((price(p) / (s * e) - expected).abs() < 2e-14);
        let asian = price(MlqmcPayoff::ArithmeticAsianCall { strike: s });
        let barrier = price(MlqmcPayoff::DownAndOutCall {
            strike: s,
            barrier: s.next_down(),
        });
        assert!((asian / (s * e) - 0.5 * expected).abs() < 2e-14);
        assert!((barrier / (s * e) - expected).abs() < 2e-14);
        assert_eq!(
            price(MlqmcPayoff::BasketDigitalCall {
                strike: s,
                payout: 1.
            }),
            exercised
        );
        assert_eq!(
            price(MlqmcPayoff::WorstOfDigitalPut {
                strikes: vec![s],
                payout: 1.
            }),
            1. - exercised
        );

        let mut pair = narrow_pair(s, e, 0., 0.);
        pair.scheme = scheme;
        pair.pre_integrate = false;
        let price = |p| try_price_gbm_mlqmc_real(&pair, &p, &alloc).unwrap() / (s * e);
        let avg = projected_sample_average(&alloc, 2, |z| 0.5 * (z[0] + z[1]).max(0.));
        let spread = projected_sample_average(&alloc, 2, |z| 0.5 * (z[0] - z[1]).max(0.));
        assert!((price(MlqmcPayoff::BasketCall { strike: s }) - avg).abs() < 2e-14);
        assert!((price(MlqmcPayoff::MargrabeExchange) - spread).abs() < 2e-14);
        let barrier = MlqmcPayoff::TwoAssetContinuousBarrier {
            barriers: [s.next_down(), s.next_up()],
            is_down: [true, false],
            payoff: TwoAssetBarrierPayoff::BasketCall { strike: s },
        };
        assert!((price(barrier) - avg).abs() < 2e-14);
    }
}

#[test]
fn true_digital_ties_pay_both_sides_and_large_drift_preserves_moneyness() {
    let a = MlqmcFixedAllocation {
        replicates: 1,
        log2_points_per_level: vec![0],
        ..single_step_allocation()
    };
    // Choose the rate to cancel this exact draw before testing the tie.
    let z = projected_sample_average(&a, 1, |z| z[0]);
    let rule = HestonIntegratedVarRule::ExactMeanSimpson;
    let v = 0.125_f64.powi(2);
    let r = -try_evaluate_smooth_qe_step_real(v, z, 1., 1., v, 0., 1., rule)
        .unwrap()
        .excess_log_return;
    let h = HestonMlqmcSpec::new(100., r, 0., 1., v, 1., v, 0., 1., 1);
    for p in [
        HestonMlqmcPayoff::DigitalCall {
            strike: 100.,
            payout: 1.,
        },
        HestonMlqmcPayoff::DigitalPut {
            strike: 100.,
            payout: 1.,
        },
    ] {
        assert_eq!(try_price_heston_mlqmc_real(&h, &p, &a).unwrap(), (-r).exp());
        let simd = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &p, &a).unwrap();
        assert!((simd.price - (-r).exp()).abs() < 2e-15);
    }
    // A long negative carry leaves both terminal spot and strike far
    // below S0, where subtracting S0 would destroy the residual.
    let mut g = GbmLocalVolMlqmcSpec::single_asset(
        100.,
        1e-30,
        70.,
        0.,
        1.,
        1,
        MlqmcGbmScheme::AntitheticLogMilstein,
    );
    g.pre_integrate = false;
    let p = MlqmcPayoff::EuropeanPut { strike: 1e-27 };
    let value = try_price_gbm_mlqmc_real(&g, &p, &a).unwrap();
    assert!((value - (1e-27 - 100. * (-70_f64).exp())).abs() < 3e-41);
}

#[test]
fn european_discounted_asset_keeps_rate_dividend_and_time_risk() {
    let a = single_step_allocation();
    // With negligible volatility each draw is on the same exercise branch.
    // Compute the discounted spot and strike independently in cash.
    for (s, k, q, r) in [
        (1e300, 5e299, 780., 780.),
        (1e300, 2e300, 780., 780.),
        (1., 1e300, 0., 740.),
    ] {
        let cash = |x: f64, y: f64| (x.ln() - y).exp();
        let stock = cash(s, q);
        let bond = cash(k, r);
        let is_call = stock > bond;
        let sign = if is_call { 1. } else { -1. };
        let pv = sign * (stock - bond);
        let gbm = if is_call {
            MlqmcPayoff::EuropeanCall { strike: k }
        } else {
            MlqmcPayoff::EuropeanPut { strike: k }
        };
        let heston = if is_call {
            HestonMlqmcPayoff::EuropeanCall { strike: k }
        } else {
            HestonMlqmcPayoff::EuropeanPut { strike: k }
        };
        for pre in [true, false] {
            let mut g = GbmLocalVolMlqmcSpec::single_asset(
                s,
                1e-30,
                q,
                r,
                1.,
                1,
                MlqmcGbmScheme::AntitheticLogMilstein,
            );
            let mut h = HestonMlqmcSpec::new(s, r, q, 1., 1e-60, 1., 1e-60, 0., 0., 1);
            g.pre_integrate = pre;
            h.use_conditional_pre_integration = pre;
            let v = try_price_and_greeks_gbm_mlqmc_simd_aad(&g, &gbm, &a).unwrap();
            let w = try_price_and_greeks_heston_mlqmc_simd_aad(&h, &heston, &a).unwrap();
            for x in [
                try_price_gbm_mlqmc_real(&g, &gbm, &a).unwrap(),
                try_price_heston_mlqmc_real(&h, &heston, &a).unwrap(),
                v.price,
                w.price,
            ] {
                assert!((x / pv - 1.).abs() < 1e-13);
            }
            for (dr, dq, dt) in [
                (
                    v.rate_sensitivity,
                    v.div_sensitivities[0],
                    v.maturity_sensitivity,
                ),
                (w.drate, w.ddiv, w.dmaturity),
            ] {
                assert!((dr / bond - sign).abs() < 2e-13, "{dr} vs {bond}");
                assert!((dq / stock + sign).abs() < 2e-13);
                assert!((dt - sign * (r * bond - q * stock)).abs() < 5e-13 * pv * r);
            }
        }
    }
}
