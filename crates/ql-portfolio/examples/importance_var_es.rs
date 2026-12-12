//! Importance-weighted 99.9% Value-at-Risk and Expected Shortfall on a 2-factor
//! correlated equity dispersion book funded by short deep-OTM geometric-basket
//! crash puts, repriced under full Black-Scholes valuation.
//!
//! The local ATM Hessian in independent factor space is symmetric indefinite
//! (`lambda_1 > 0 > lambda_2`), so a single indefinite tilt inflates the
//! dispersion wing while compressing the joint-crash direction — missing deep
//! crash-put losses and biasing ES downward. Defensive mixing bounds all
//! likelihood ratios by `1 / m_orig`, and a two-wing mixture combining the
//! indefinite local tilt with a joint-crash tilt yields calibrated VaR CIs and
//! tight Sun-Hong (2010) ES standard errors.
use ql_instruments::{EuropeanOption, OptionType};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf};
use ql_portfolio::{
    ImportanceTailRiskEstimate, MultiFactorQuadraticLossSpec, MultiFactorQuadraticMixture,
    QuadraticTiltError,
};

const T: f64 = 0.25;
const CRASH_EXPIRY: f64 = 0.35;
const VOL: f64 = 0.35;
const RHO: f64 = 0.60;
const CRASH_STRIKE: f64 = 0.72;
const CRASH_QTY: f64 = 8.0;
const PROXY_LIMIT: f64 = 0.55;
const ALPHA: f64 = 0.999;
const CI_Z: f64 = 1.959_963_984_540_054;
const N: u32 = 32_768;

fn basket_vol() -> f64 {
    VOL * (0.5 * (1.0 + RHO)).sqrt()
}

fn log_returns(z: &[f64]) -> (f64, f64) {
    let v = VOL * T.sqrt();
    let x1 = v * z[0];
    let x2 = v * (RHO * z[0] + (1.0 - RHO * RHO).sqrt() * z[1]);
    (x1, x2)
}

fn book_liability(s1: f64, s2: f64, elapsed: f64) -> f64 {
    let call =
        |s| EuropeanOption::new(s, 1.0, 1.0 - elapsed, VOL, 1.0, OptionType::Call).price::<f64>();
    let basket = (s1 * s2).sqrt();
    let crash_put = EuropeanOption::new(
        basket,
        CRASH_STRIKE,
        CRASH_EXPIRY - elapsed,
        basket_vol(),
        1.0,
        OptionType::Put,
    )
    .price::<f64>();
    call(s2) - call(s1) + CRASH_QTY * crash_put
}

fn loss_at(factors: &[f64], initial: f64) -> f64 {
    let (x1, x2) = log_returns(factors);
    book_liability(x1.exp(), x2.exp(), T) - initial
}

fn local_proxy(initial: f64, threshold: f64) -> MultiFactorQuadraticLossSpec {
    let v = VOL * T.sqrt();
    let rho_perp = (1.0 - RHO * RHO).sqrt();
    let l = [[v, 0.0], [v * RHO, v * rho_perp]];

    let w_call = VOL * (1.0 - T).sqrt();
    let d1_call = 0.5 * w_call;
    let delta_call = norm_cdf(d1_call);
    let gamma_call = norm_pdf(d1_call) / w_call;
    let curv_call = delta_call + gamma_call;

    let w_crash = basket_vol() * (CRASH_EXPIRY - T).sqrt();
    let d1_crash = (-CRASH_STRIKE.ln() + 0.5 * w_crash * w_crash) / w_crash;
    let delta_crash = CRASH_QTY * (norm_cdf(d1_crash) - 1.0);
    let curv_crash = CRASH_QTY * (norm_cdf(d1_crash) - 1.0 + norm_pdf(d1_crash) / w_crash);

    let gx = [
        -delta_call + 0.5 * delta_crash,
        delta_call + 0.5 * delta_crash,
    ];
    let hx = [
        [-curv_call + 0.25 * curv_crash, 0.25 * curv_crash],
        [0.25 * curv_crash, curv_call + 0.25 * curv_crash],
    ];

    let mut a = vec![0.0; 2];
    let mut b = vec![vec![0.0; 2]; 2];
    for i in 0..2 {
        a[i] = l[0][i] * gx[0] + l[1][i] * gx[1];
        for j in 0..2 {
            let mut sum = 0.0;
            for r in 0..2 {
                for c in 0..2 {
                    sum += l[r][i] * hx[r][c] * l[c][j];
                }
            }
            b[i][j] = 0.5 * sum;
        }
    }
    let off = 0.5 * (b[0][1] + b[1][0]);
    b[0][1] = off;
    b[1][0] = off;

    MultiFactorQuadraticLossSpec {
        constant_drift_c0: book_liability(1.0, 1.0, T) - initial,
        linear_delta: a,
        quadratic_gamma: b,
        noise_volatility: 0.0,
        threshold,
    }
}

fn joint_crash_tilt() -> MultiFactorQuadraticLossSpec {
    let rho_perp = (1.0 - RHO * RHO).sqrt();
    let d0 = -(1.0 + RHO);
    let d1 = -rho_perp;
    let norm = d0.hypot(d1);
    MultiFactorQuadraticLossSpec::from_diagonal(
        0.0,
        vec![d0 / norm, d1 / norm],
        vec![0.0, 0.0],
        0.0,
        3.2,
    )
    .unwrap()
}

fn build_shocks(seed: u64, n: u32) -> (Vec<[f64; 2]>, Vec<f64>) {
    let rng = PhiloxRng::new(seed);
    let mut zs = Vec::with_capacity(n as usize);
    let mut eps = Vec::with_capacity(n as usize);
    for i in 0..n {
        let [z0, z1, e, _] = rng.normal4(0, i);
        zs.push([z0, z1]);
        eps.push(e);
    }
    (zs, eps)
}

fn estimate_risk(
    mix: &MultiFactorQuadraticMixture,
    zs: &[[f64; 2]],
    eps: &[f64],
    initial: f64,
) -> ImportanceTailRiskEstimate {
    let shocks: Vec<(&[f64], f64)> = zs
        .iter()
        .zip(eps)
        .map(|(z, &e)| (z.as_slice(), e))
        .collect();
    mix.try_estimate_shared_var_es(ALPHA, CI_Z, &shocks, |factors, _| {
        Ok::<f64, QuadraticTiltError>(loss_at(factors, initial))
    })
    .unwrap()
}

fn main() {
    let initial = book_liability(1.0, 1.0, 0.0);
    let local = local_proxy(initial, PROXY_LIMIT)
        .try_quadratic_tilt()
        .unwrap();
    let crash = joint_crash_tilt().try_quadratic_tilt().unwrap();

    let lr_prob = local.lugannani_rice_tail_probability().unwrap();
    println!("local proxy Lugannani-Rice P(Q > {PROXY_LIMIT:.2}) = {lr_prob:.6e}");

    let single =
        MultiFactorQuadraticMixture::from_components(2, &[(1.0, Some(local.clone()))]).unwrap();
    let defensive = MultiFactorQuadraticMixture::from_components(
        2,
        &[(0.85, Some(local.clone())), (0.15, None)],
    )
    .unwrap();
    let two_wing = MultiFactorQuadraticMixture::from_components(
        2,
        &[(0.45, Some(local)), (0.45, Some(crash)), (0.10, None)],
    )
    .unwrap();

    let (zs, eps) = build_shocks(107, N);
    for (label, mix) in [
        ("single tilt", &single),
        ("defensive  ", &defensive),
        ("two-wing   ", &two_wing),
    ] {
        let est = estimate_risk(mix, &zs, &eps, initial);
        let ci = match est.var_confidence_interval {
            Some((lo, hi)) => format!("[{lo:.4}, {hi:.4}]"),
            None => "none".to_string(),
        };
        println!(
            "{label}  VaR99.9={:.4}  CI={ci}  ES99.9={:.4} +/- {:.4}  p_hat={:.4e} +/- {:.2e}",
            est.var,
            est.expected_shortfall,
            est.es_standard_error,
            est.tail_probability_at_var,
            est.tail_probability_standard_error
        );
    }
}

#[test]
fn two_wing_importance_var_es_eliminates_single_tilt_crash_bias() {
    let initial = book_liability(1.0, 1.0, 0.0);
    let local = local_proxy(initial, PROXY_LIMIT)
        .try_quadratic_tilt()
        .unwrap();
    let crash = joint_crash_tilt().try_quadratic_tilt().unwrap();

    // Lugannani-Rice proxy probability is finite and in (0, 1).
    let lr_prob = local.lugannani_rice_tail_probability().unwrap();
    assert!(lr_prob > 0.0 && lr_prob < 0.05, "lr_prob={lr_prob:e}");

    let single =
        MultiFactorQuadraticMixture::from_components(2, &[(1.0, Some(local.clone()))]).unwrap();
    let defensive = MultiFactorQuadraticMixture::from_components(
        2,
        &[(0.85, Some(local.clone())), (0.15, None)],
    )
    .unwrap();
    let two_wing = MultiFactorQuadraticMixture::from_components(
        2,
        &[(0.45, Some(local)), (0.45, Some(crash)), (0.10, None)],
    )
    .unwrap();

    let (zs, eps) = build_shocks(107, N);
    let est_single = estimate_risk(&single, &zs, &eps, initial);
    let est_def = estimate_risk(&defensive, &zs, &eps, initial);
    let est_two = estimate_risk(&two_wing, &zs, &eps, initial);

    // Coherent ordering ES >= VaR on all proposals.
    for est in [est_single, est_def, est_two] {
        assert!(est.expected_shortfall >= est.var);
    }

    // Single indefinite tilt misses deep basket crash-put losses, biasing ES downward.
    assert!(
        est_single.expected_shortfall
            < est_two.expected_shortfall - 5.0 * est_two.es_standard_error,
        "single ES={:.4} vs two-wing ES={:.4} +/- {:.4}",
        est_single.expected_shortfall,
        est_two.expected_shortfall,
        est_two.es_standard_error
    );

    // Defensive and two-wing agree within combined sampling uncertainty, while two-wing
    // achieves a much tighter ES SE and VaR CI.
    assert!(
        (est_two.expected_shortfall - est_def.expected_shortfall).abs()
            < 4.0 * (est_def.es_standard_error + est_two.es_standard_error),
        "two ES={:.4} (se {:.4}) vs def ES={:.4} (se {:.4})",
        est_two.expected_shortfall,
        est_two.es_standard_error,
        est_def.expected_shortfall,
        est_def.es_standard_error
    );
    assert!(
        est_two.es_standard_error < 0.35 * est_def.es_standard_error,
        "two se={:.5} vs def se={:.5}",
        est_two.es_standard_error,
        est_def.es_standard_error
    );

    let (lo_two, hi_two) = est_two.var_confidence_interval.unwrap();
    let (lo_def, hi_def) = est_def.var_confidence_interval.unwrap();
    assert!(lo_two <= est_two.var && est_two.var <= hi_two);
    assert!(
        hi_two - lo_two < hi_def - lo_def,
        "two CI width={:.4} vs def CI width={:.4}",
        hi_two - lo_two,
        hi_def - lo_def
    );
}
