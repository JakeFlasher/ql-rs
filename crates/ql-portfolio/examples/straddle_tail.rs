//! Probability of a loss above 0.90 on a short one-year ATM straddle.
//! Reprice after three months at zero rates and carry. The horizon spot is
//! exp(σ√T Z) under a zero log-drift scenario law. The strike and initial spot are one.
use ql_instruments::{EuropeanOption, OptionType};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf};
use ql_portfolio::GlassermanImportanceSamplingVaRSpec as Spec;

const T: f64 = 0.25;
const VOL: f64 = 0.4;
const LIMIT: f64 = 0.90;
const N: u32 = 131_072;

fn straddle(spot: f64, expiry: f64, vol: f64) -> f64 {
    [OptionType::Call, OptionType::Put]
        .into_iter()
        .map(|side| EuropeanOption::new(spot, 1., expiry, vol, 1., side).price::<f64>())
        .sum()
}

fn proxy(vol: f64, limit: f64) -> Spec<f64> {
    let v = vol * T.sqrt();
    let w = vol * (1. - T).sqrt();
    let delta = 2. * norm_cdf(w / 2.) - 1.;
    let gamma = 2. * norm_pdf(w / 2.) / w;
    // Taylor expansion in the log shock. The second derivative includes delta.
    Spec {
        portfolio_linear_delta_exposure_a: v * delta,
        portfolio_quadratic_gamma_exposure_b: 0.5 * v * v * (delta + gamma),
        idiosyncratic_noise_volatility_sigma_e: 0.,
        constant_loss_drift_c0: straddle(1., 1. - T, vol) - straddle(1., 1., vol),
        tail_loss_threshold_x: limit,
        confidence_level_alpha: 0.99,
        effective_sample_paths_n: f64::from(N),
    }
}

fn main() {
    let tilt = proxy(VOL, LIMIT).try_quadratic_tilt().unwrap();
    let initial = straddle(1., 1., VOL);
    let rng = PhiloxRng::new(61);
    let (mut full, mut approx, mut missed) = (0., 0., 0.);
    for i in 0..N {
        let [z, e, _, _] = rng.normal4(0, i);
        let draw = tilt.try_repricing_draw(z, e).unwrap();
        let spot = (VOL * T.sqrt() * draw.factor).exp();
        let loss = straddle(spot, 1. - T, VOL) - initial;
        let proxy_log = tilt.try_log_contribution(z, e).unwrap();
        approx += proxy_log.exp();
        if loss > LIMIT {
            let weight = draw.log_likelihood_ratio.exp();
            full += weight;
            if proxy_log == f64::NEG_INFINITY {
                missed += weight;
            }
        }
    }
    let n = f64::from(N);
    println!(
        "Repriced {:.7e}   quadratic {:.7e}   true hits missed by proxy {:.7e}",
        full / n,
        approx / n,
        missed / n
    );
}

#[test]
fn repricing_recovers_a_loss_that_the_proxy_misses() {
    let tilt = proxy(VOL, LIMIT).try_quadratic_tilt().unwrap();
    let z = (4. - tilt.factor_mean()) / tilt.factor_std_dev();
    let draw = tilt.try_repricing_draw(z, 0.).unwrap();
    let spot = (VOL * T.sqrt() * draw.factor).exp();
    assert!(straddle(spot, 1. - T, VOL) - straddle(1., 1., VOL) > LIMIT);
    assert_eq!(tilt.try_contribution(z, 0.), Ok(0.));
    assert!(draw.log_likelihood_ratio > tilt.log_weight_bound());
}
