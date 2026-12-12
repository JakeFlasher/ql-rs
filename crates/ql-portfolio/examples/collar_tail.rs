//! Probability of a 3-month tail loss above 0.65 on a 1-year ATM collar funded
//! by short 4-month deep-OTM crash puts (strike 0.72), repriced at zero rates
//! and carry under spot = exp(σ√T Z). The local ATM quadratic tilt shifts right
//! toward the upside call tail, causing severe weight spikes on downside crashes.
//! Defensive mixing bounds all weights by 1/m_orig; two-wing mixing cuts variance.
use ql_instruments::{EuropeanOption, OptionType};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf};
use ql_portfolio::{GaussianQuadraticMixture, GlassermanImportanceSamplingVaRSpec as Spec};

const T: f64 = 0.25;
const CRASH_EXPIRY: f64 = 0.35;
const VOL: f64 = 0.35;
const CRASH_STRIKE: f64 = 0.72;
const CRASH_QTY: f64 = 8.;
const LIMIT: f64 = 0.65;
const N: u32 = 131_072;

// Short 1.0 ATM call + long 1.0 ATM put (1y) + short 8.0 deep-OTM crash puts (0.35y).
fn book_liability(spot: f64, elapsed: f64) -> f64 {
    let opt = |k, tau, side| EuropeanOption::new(spot, k, tau, VOL, 1., side).price::<f64>();
    opt(1., 1. - elapsed, OptionType::Call) - opt(1., 1. - elapsed, OptionType::Put)
        + CRASH_QTY * opt(CRASH_STRIKE, CRASH_EXPIRY - elapsed, OptionType::Put)
}

fn local_proxy() -> Spec<f64> {
    let v = VOL * T.sqrt();
    let w_crash = VOL * (CRASH_EXPIRY - T).sqrt();
    let d1_crash = (-CRASH_STRIKE.ln() + 0.5 * w_crash * w_crash) / w_crash;
    let delta = 1. + CRASH_QTY * (norm_cdf(d1_crash) - 1.);
    let gamma = CRASH_QTY * norm_pdf(d1_crash) / w_crash;
    Spec {
        portfolio_linear_delta_exposure_a: v * delta,
        portfolio_quadratic_gamma_exposure_b: 0.5 * v * v * (delta + gamma),
        idiosyncratic_noise_volatility_sigma_e: 0.,
        constant_loss_drift_c0: book_liability(1., T) - book_liability(1., 0.),
        tail_loss_threshold_x: LIMIT,
        confidence_level_alpha: 0.99,
        effective_sample_paths_n: f64::from(N),
    }
}

fn crash_shift_tilt() -> Spec<f64> {
    Spec {
        portfolio_linear_delta_exposure_a: -1.,
        portfolio_quadratic_gamma_exposure_b: 0.,
        idiosyncratic_noise_volatility_sigma_e: 0.,
        constant_loss_drift_c0: 0.,
        tail_loss_threshold_x: 3.1,
        confidence_level_alpha: 0.99,
        effective_sample_paths_n: f64::from(N),
    }
}

fn loss_at(factor: f64, initial: f64) -> f64 {
    book_liability((VOL * T.sqrt() * factor).exp(), T) - initial
}

fn estimate_mix(mix: &GaussianQuadraticMixture, initial: f64) -> (f64, f64) {
    let rng = PhiloxRng::new(73);
    let (mut sum, mut sum_sq) = (0., 0.);
    for i in 0..N {
        let [z, e, _, _] = rng.normal4(0, i);
        let y = mix
            .try_evaluate(z, e, |factor, _| {
                Ok::<f64, ql_portfolio::QuadraticTiltError>(if loss_at(factor, initial) > LIMIT {
                    1.
                } else {
                    0.
                })
            })
            .unwrap();
        sum += y;
        sum_sq += y * y;
    }
    let n = f64::from(N);
    let mean = sum / n;
    let se = ((sum_sq / n - mean * mean).max(0.) / n).sqrt();
    (mean, se)
}

fn main() {
    let initial = book_liability(1., 0.);
    let upside = local_proxy().try_quadratic_tilt().unwrap();
    let crash = crash_shift_tilt().try_quadratic_tilt().unwrap();
    let single = GaussianQuadraticMixture::from_components(&[(1., Some(upside))]).unwrap();
    let defensive =
        GaussianQuadraticMixture::from_components(&[(0.85, Some(upside)), (0.15, None)]).unwrap();
    let two_wing = GaussianQuadraticMixture::from_components(&[
        (0.45, Some(upside)),
        (0.45, Some(crash)),
        (0.10, None),
    ])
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
fn defensive_and_two_wing_mixtures_tame_downside_crash_weight_spike() {
    let initial = book_liability(1., 0.);
    let upside = local_proxy().try_quadratic_tilt().unwrap();
    let crash = crash_shift_tilt().try_quadratic_tilt().unwrap();
    assert!(upside.factor_mean() > 0.);
    // Downside crash triggers severe true loss while single-tilt weight spikes >> 1.
    let crash_factor = -3.2;
    assert!(loss_at(crash_factor, initial) > LIMIT);
    let z_single = (crash_factor - upside.factor_mean()) / upside.factor_std_dev();
    let single_draw = upside.try_repricing_draw(z_single, 0.).unwrap();
    assert!(single_draw.log_likelihood_ratio.exp() > 400.);

    let defensive =
        GaussianQuadraticMixture::from_components(&[(0.85, Some(upside)), (0.15, None)]).unwrap();
    let def_draw = defensive.try_component_draw(1, crash_factor, 0.).unwrap();
    let def_bound = defensive.defensive_log_weight_bound().unwrap();
    assert!(def_draw.log_likelihood_ratio <= def_bound + 1e-15);
    assert!((def_bound.exp() - 1. / 0.15).abs() < 1e-14);

    let two_wing = GaussianQuadraticMixture::from_components(&[
        (0.45, Some(upside)),
        (0.45, Some(crash)),
        (0.10, None),
    ])
    .unwrap();
    let two_draw = two_wing
        .try_component_draw(1, crash_factor - crash.factor_mean(), 0.)
        .unwrap();
    assert!(two_draw.log_likelihood_ratio.exp() < 1.);
    // Verify two-wing mixture achieves much lower standard error than defensive-only.
    let (_, se_def) = estimate_mix(&defensive, initial);
    let (p_two, se_two) = estimate_mix(&two_wing, initial);
    assert!(se_two < 0.2 * se_def, "se_two={se_two:e} se_def={se_def:e}");
    assert!((p_two - 2.49e-3).abs() < 5e-5, "p_two={p_two:e}");
}
