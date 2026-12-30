use ql_mc::{HestonQeError, HestonQeStep};
use ql_models::HestonParams;

fn p(kappa: f64, theta: f64, sigma_v: f64, rho: f64) -> HestonParams<f64> {
    HestonParams {
        v0: 0.065,
        kappa,
        theta,
        sigma_v,
        rho,
    }
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() <= t, "{x:.16e} != {y:.16e} tolerance {t:.3e}");
}

#[test]
fn both_variance_laws_and_the_exponential_atom_have_correct_log_returns() {
    for (model, v, dt, zv, r, vn) in [
        (
            p(2.1, 0.045, 0.39, -0.75),
            0.065,
            0.09,
            -0.83,
            0.06742947110876468,
            0.038640369630388055,
        ),
        (
            p(0.6, 0.015, 1., -0.7),
            0.002,
            0.25,
            2.13,
            -0.032691377749390654,
            0.08450916699943962,
        ),
        (
            p(0.6, 0.015, 1., -0.7),
            0.002,
            0.25,
            0.,
            0.01036540839786165,
            0.0,
        ),
    ] {
        let step = HestonQeStep::new(&model, dt, 0.003).unwrap();
        let (got, next) = step.advance(v, 0.41, zv).unwrap();
        close(got, r, 4e-15);
        close(next, vn, 4e-15);
    }
}

#[test]
fn conditional_variance_moments_and_discounted_asset_martingale() {
    let carry = -0.017;
    for (model, v, dt) in [
        (p(2.1, 0.045, 0.39, -0.75), 0.065, 0.09),
        (p(0.6, 0.015, 1., -0.7), 0.002, 0.25),
        (p(0., 0.1, 0.6, 0.4), 0.003, 0.5),
    ] {
        let step = HestonQeStep::new(&model, dt, carry).unwrap();
        let k = model.kappa;
        let e = (-k * dt).exp();
        let l = if k == 0. { dt } else { -(-k * dt).exp_m1() / k };
        let m = v * e + model.theta * (1. - e);
        let s2 = model.sigma_v.powi(2) * l * (v * e + 0.5 * model.theta * (1. - e));
        // Integrate over z_variance; integrate the independent, conditionally
        // normal z_asset exactly. This also covers the atom away from z=0.
        let mut sums = [0.; 3];
        let n = 8192;
        let h = 20.0 / n as f64;
        for i in 0..=n {
            let z = -10. + h * i as f64;
            let (r, x) = step.advance(v, 0., z).unwrap();
            let iv = (1. - model.rho.powi(2)) * dt * 0.5 * (v + x);
            let weight = h / 3.0
                * if i == 0 || i == n {
                    1.
                } else if i % 2 == 0 {
                    2.
                } else {
                    4.
                }
                * (-0.5 * z * z).exp()
                / std::f64::consts::TAU.sqrt();
            for (s, y) in sums.iter_mut().zip([x, x * x, (r - carry + iv / 2.).exp()]) {
                *s += weight * y;
            }
        }
        close(sums[0], m, 4e-8);
        close(sums[1], s2 + m * m, 1e-9);
        close(sums[2], 1.0, 5e-8);
    }
}

#[test]
fn zero_speed_deterministic_variance_small_vol_of_vol_and_gaussian_tail() {
    let v = 0.05;
    let dt = 0.42;
    let (za, zv) = (-0.4, 0.71);
    let carry = 0.013;
    let model = p(1.7, 0.015, 0., -0.8);
    let s = HestonQeStep::new(&model, dt, carry).unwrap();
    let (r, next) = s.advance(v, za, zv).unwrap();
    let decay = (-model.kappa * dt).exp();
    let integral = model.theta * dt + (v - model.theta) * (1. - decay) / model.kappa;
    close(next, model.theta + (v - model.theta) * decay, 1e-15);
    close(r, carry - integral * 0.5 + integral.sqrt() * za, 1e-15);
    let rho = -0.8;
    let tiny = HestonQeStep::new(&p(0., 0.03, 1e-250, rho), dt, carry).unwrap();
    let (r, x) = tiny.advance(v, za, zv).unwrap();
    close(x, v, 2e-17);
    close(
        r,
        carry - 0.5 * v * dt + (v * dt).sqrt() * (rho * zv + (1. - rho * rho).sqrt() * za),
        2e-15,
    );
    assert_eq!(tiny.advance(0., za, zv).unwrap(), (carry, 0.));

    let m = 0.003;
    let dt = 0.5;
    let eta = 0.6;
    let step = HestonQeStep::new(&p(0., 0.01, eta, 0.), dt, carry).unwrap();
    let scale = (m + eta * eta * dt) / 2.;
    // log normal survival at +40, well below a representable probability.
    let want = scale * ((m / scale).ln() + 804.6084420137538);
    let (r, x) = step.advance(m, za, 40.).unwrap();
    close(x, want, 2e-13);
    let iv = dt * (m + x) / 2.;
    close(r, carry - iv / 2. + iv.sqrt() * za, 5e-14);
}

#[test]
fn positive_integrated_volatility_can_survive_variance_underflow() {
    let v = 1e-200;
    let dt = 1e-125;
    let step = HestonQeStep::new(&p(0., 0., 0., 0.), dt, 0.).unwrap();
    let (r, next) = step.advance(v, 1., 0.).unwrap();
    assert_eq!(next, v);
    close(r / (v.sqrt() * dt.sqrt()), 1., 1e-15);

    // From zero, V(s) = theta * s + O(s²) for unit reversion speed.
    let step = HestonQeStep::new(&p(1., v, 0., 0.), 1e-100, 0.).unwrap();
    let (r, _) = step.advance(0., 1., 0.).unwrap();
    close(r / (1e-100 * (0.5 * v).sqrt()), 1., 1e-15);
}

#[test]
fn missing_exponential_moment_never_falls_back_to_an_uncorrected_drift() {
    for model in [p(0.5, 0.0, 0.5, 0.85), p(1., 0.5, 1.0, 1.0)] {
        let s = HestonQeStep::new(&model, 10., 0.02).unwrap();
        assert_eq!(
            s.advance(0.01, 0., 0.),
            Err(HestonQeError::MomentDoesNotExist)
        );
    }
    let valid = p(1., 0.05, 0.3, -0.6);
    assert!(matches!(
        HestonQeStep::new(&valid, 0., 0.),
        Err(HestonQeError::InvalidInput)
    ));
    let step = HestonQeStep::new(&valid, 0.1, 0.).unwrap();
    assert_eq!(
        step.advance(-0.001, 0., 0.),
        Err(HestonQeError::InvalidInput)
    );
    assert_eq!(
        step.advance(0., f64::NAN, 0.),
        Err(HestonQeError::InvalidInput)
    );
}

#[test]
fn tiny_vol_of_vol_matches_the_integrated_clock_on_coarse_steps() {
    let v = 0.065;
    let carry = -0.013;
    for rho in [-0.8_f64, 0., 0.8] {
        for theta in [v, 0.01] {
            let kappa = 20.;
            let iv = theta + (v - theta) * -f64::exp_m1(-kappa) / kappa;
            let (za, zv) = (-0.4, 0.71);
            let expected = carry - 0.5 * iv + iv.sqrt() * (rho * zv + (1. - rho * rho).sqrt() * za);
            for sigma in [1e-250, 1e-14, 1e-9, 1e-7] {
                let step = HestonQeStep::new(&p(kappa, theta, sigma, rho), 1., carry).unwrap();
                let (r, next) = step.advance(v, za, zv).unwrap();
                close(r, expected, 2e-15 + sigma);
                close(next, theta + (v - theta) * (-kappa).exp(), 2e-15 + sigma);
            }
        }
    }
}

#[test]
fn near_deterministic_qe_is_smooth_and_preserves_conditional_forward() {
    let v: f64 = 0.065;
    let k: f64 = 20.;
    let carry = 0.017;
    let pole = (2. * k * v * f64::EPSILON.sqrt() / -(-2. * k).exp_m1()).sqrt();
    for rho in [-0.8_f64, 0., 0.8] {
        let step = |sigma| HestonQeStep::new(&p(k, v, sigma, rho), 1., carry).unwrap();
        let value = |ratio| step(pole * ratio).advance(v, 0.1, 0.6).unwrap().0;
        let h = 1e-6;
        close(value(1. + h) - value(1.), value(1.) - value(1. - h), 1e-12);
        // Integrate over z_variance and recover the independent standard
        // deviation from the two log returns at z_asset = 0, 1.
        let step = step(pole / 2_f64.sqrt());
        let mut forward = 0.;
        let dx = 0.125;
        for i in -80..=80 {
            let z = i as f64 * dx;
            let r = step.advance(v, 0., z).unwrap().0;
            let sd = step.advance(v, 1., z).unwrap().0 - r;
            forward +=
                dx * (r - carry + 0.5 * (sd * sd - z * z)).exp() / std::f64::consts::TAU.sqrt();
        }
        close(forward, 1., 1e-13);
    }
}
