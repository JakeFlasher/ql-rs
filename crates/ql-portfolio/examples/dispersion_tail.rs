//! Probability of a 3-month tail loss above 0.55 on a 2-factor correlated
//! equity dispersion book (long 1y ATM call on Asset 1, short 1y ATM call on
//! Asset 2) funded by short 4.2-month deep-OTM geometric-basket crash puts
//! (strike 0.72), repriced at zero rates and carry.
//! The local ATM Hessian in independent factor space is symmetric indefinite
//! (λ₁ > 0 > λ₂), so the single indefinite tilt inflates the dispersion wing
//! while compressing the concave direction — causing severe weight spikes on
//! joint crashes. Defensive mixing bounds all weights by 1/m_orig, and adding a
//! joint-crash wing slashes variance across both tails.
use ql_instruments::{EuropeanOption, OptionType};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf};
use ql_portfolio::{MultiFactorQuadraticLossSpec, MultiFactorQuadraticMixture};

const T: f64 = 0.25;
const CRASH_EXPIRY: f64 = 0.35;
const VOL: f64 = 0.35;
const RHO: f64 = 0.60;
const CRASH_STRIKE: f64 = 0.72;
const CRASH_QTY: f64 = 8.0;
const LIMIT: f64 = 0.55;
const N: u32 = 131_072;

fn basket_vol() -> f64 {
    VOL * (0.5 * (1.0 + RHO)).sqrt()
}

fn log_returns(z: &[f64]) -> (f64, f64) {
    let v = VOL * T.sqrt();
    let x1 = v * z[0];
    let x2 = v * (RHO * z[0] + (1.0 - RHO * RHO).sqrt() * z[1]);
    (x1, x2)
}

// Long 1.0 ATM call on S1 + short 1.0 ATM call on S2 + short CRASH_QTY basket crash puts.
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

fn local_proxy(initial: f64) -> MultiFactorQuadraticLossSpec {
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

    // Gradient and Hessian in log-return coordinates (x1, x2), with log G = 0.5*(x1 + x2).
    let gx = [
        -delta_call + 0.5 * delta_crash,
        delta_call + 0.5 * delta_crash,
    ];
    let hx = [
        [-curv_call + 0.25 * curv_crash, 0.25 * curv_crash],
        [0.25 * curv_crash, curv_call + 0.25 * curv_crash],
    ];

    // Map to independent factor coordinates Z via x = L Z: a = L^T gx, B = 0.5 * L^T Hx L.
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
    // Enforce exact floating-point symmetry on off-diagonals.
    let off = 0.5 * (b[0][1] + b[1][0]);
    b[0][1] = off;
    b[1][0] = off;

    MultiFactorQuadraticLossSpec {
        constant_drift_c0: book_liability(1.0, 1.0, T) - initial,
        linear_delta: a,
        quadratic_gamma: b,
        noise_volatility: 0.0,
        threshold: LIMIT,
    }
}

fn joint_crash_tilt() -> MultiFactorQuadraticLossSpec {
    // Unit-norm direction along negative basket log-return -(x1 + x2)/2.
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

fn estimate_mix(mix: &MultiFactorQuadraticMixture, initial: f64) -> (f64, f64) {
    let rng = PhiloxRng::new(79);
    let (mut sum, mut sum_sq) = (0.0, 0.0);
    for i in 0..N {
        let [z0, z1, e, _] = rng.normal4(0, i);
        let y = mix
            .try_evaluate(&[z0, z1], e, |factors, _| {
                Ok::<f64, ql_portfolio::QuadraticTiltError>(if loss_at(factors, initial) > LIMIT {
                    1.0
                } else {
                    0.0
                })
            })
            .unwrap();
        sum += y;
        sum_sq += y * y;
    }
    let n = f64::from(N);
    let mean = sum / n;
    let se = ((sum_sq / n - mean * mean).max(0.0) / n).sqrt();
    (mean, se)
}

fn main() {
    let initial = book_liability(1.0, 1.0, 0.0);
    let local = local_proxy(initial).try_quadratic_tilt().unwrap();
    let crash = joint_crash_tilt().try_quadratic_tilt().unwrap();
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
    for (label, mix) in [
        ("single tilt", &single),
        ("defensive  ", &defensive),
        ("two-wing   ", &two_wing),
    ] {
        let (mean, se) = estimate_mix(mix, initial);
        println!(
            "{label}  prob={mean:.6e}  se={se:.3e}  weight_bound={:?}",
            mix.defensive_log_weight_bound().map(f64::exp)
        );
    }
}

#[test]
fn indefinite_dispersion_mixtures_tame_joint_crash_weight_spike() {
    let initial = book_liability(1.0, 1.0, 0.0);
    let local = local_proxy(initial).try_quadratic_tilt().unwrap();
    let crash = joint_crash_tilt().try_quadratic_tilt().unwrap();

    // Local ATM Hessian is indefinite: lambda_1 > 0 > lambda_2 => sd_0 > 1 > sd_1.
    let sds = local.eigen_std_devs();
    assert!(sds[0] > 1.0 && sds[1] < 1.0, "sds={sds:?}");

    // Joint equity crash (S1 plunges, dragging S2 down through correlation rho = 0.6)
    // triggers a severe basket-put loss along the compressed concave mode (sd_1 < 1),
    // causing the single indefinite tilt's likelihood ratio to spike sharply.
    let crash_point = [-4.5, 0.2];
    assert!(loss_at(&crash_point, initial) > LIMIT);

    let defensive = MultiFactorQuadraticMixture::from_components(
        2,
        &[(0.85, Some(local.clone())), (0.15, None)],
    )
    .unwrap();
    let def_draw = defensive.try_component_draw(1, &crash_point, 0.0).unwrap();
    let def_bound = defensive.defensive_log_weight_bound().unwrap();
    assert!(def_draw.log_likelihood_ratio <= def_bound + 1e-15);
    assert!((def_bound.exp() - 1.0 / 0.15).abs() < 1e-14);

    // Compare single tilt density ratio at crash_point against defensive bound.
    let single = MultiFactorQuadraticMixture::from_components(
        2,
        &[(1.0 - 1e-12, Some(local.clone())), (1e-12, None)],
    )
    .unwrap();
    let near_single = single.try_component_draw(1, &crash_point, 0.0).unwrap();
    let single_weight = near_single.log_likelihood_ratio.exp();
    assert!(
        single_weight > 100.0,
        "single_weight={single_weight:e} means={:?} sds={:?}",
        local.eigen_means(),
        sds
    );

    let two_wing = MultiFactorQuadraticMixture::from_components(
        2,
        &[
            (0.45, Some(local)),
            (0.45, Some(crash.clone())),
            (0.10, None),
        ],
    )
    .unwrap();
    let crash_means = crash.eigen_means();
    let z_crash = [
        crash_point[0] - crash_means[0],
        crash_point[1] - crash_means[1],
    ];
    let two_draw = two_wing.try_component_draw(1, &z_crash, 0.0).unwrap();
    assert!(two_draw.log_likelihood_ratio.exp() < 1.0);

    let (p_def, se_def) = estimate_mix(&defensive, initial);
    let (p_two, se_two) = estimate_mix(&two_wing, initial);
    assert!(
        se_two < 0.25 * se_def,
        "se_two={se_two:e} se_def={se_def:e}"
    );
    assert!(
        (p_two - p_def).abs() < 4.0 * (se_def + se_two),
        "p_two={p_two:e} p_def={p_def:e}"
    );
}
