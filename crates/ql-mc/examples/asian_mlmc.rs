//! One-year arithmetic Asian call with equally spaced right-endpoint fixings.
//! Run with `cargo run -p ql-mc --example asian_mlmc`.
//! [Giles (2008), §6.1.2](https://people.maths.ox.ac.uk/gilesm/files/OPRE_2008.pdf).
//! Exact GBM transitions leave only the averaging grid to refine.
use ql_mc::{
    AsianArithmeticRqmcSpec, MlmcConfig, PhiloxRng, adaptive_mlmc_with_diagnostics,
    try_price_asian_arithmetic_rqmc,
};

const SPOT: f64 = 100.;
const RATE: f64 = 0.04;
const DIV: f64 = 0.01;
const VOL: f64 = 0.20;

fn coupled(n: usize, strike: f64, vol: f64, normals: impl Iterator<Item = f64>) -> (f64, f64) {
    let dt = 1. / n as f64;
    let drift = (RATE - DIV - 0.5 * vol * vol) * dt;
    let diffusion = vol * dt.sqrt();
    let mut shock = 0.;
    let (mut fine, mut coarse) = ([0.; 2], [0.; 2]);
    for (i, z) in (1..=n).zip(normals) {
        shock += diffusion * z;
        for (j, noise) in [shock, -shock].into_iter().enumerate() {
            let spot = SPOT * (drift * i as f64 + noise).exp();
            fine[j] += spot;
            // Each second fixing is also the exact coarse GBM level.
            if i % 2 == 0 {
                coarse[j] += spot;
            }
        }
    }
    let paired_call = |sums: [f64; 2], weight: f64| {
        let [a, b] = sums.map(|s| (s * weight - strike).max(0.));
        0.5 * (-RATE).exp() * (a + b)
    };
    (
        paired_call(fine, dt),
        if n == 1 {
            0.
        } else {
            paired_call(coarse, 2. * dt)
        },
    )
}

// Discount the geometric sum of forward prices and its continuous-time integral.
fn zero_strike(n: usize) -> (f64, f64) {
    let carry = RATE - DIV;
    let discounted_spot = SPOT * (-RATE).exp();
    if carry == 0. {
        return (discounted_spot, discounted_spot);
    }
    let limit = discounted_spot * carry.exp_m1() / carry;
    let h = carry / n as f64;
    (limit * h / -(-h).exp_m1(), limit)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = MlmcConfig {
        tolerance: 0.05,
        max_level: 9,
        min_samples: 256,
        seed: 42,
    };
    for strike in [0., SPOT] {
        let run = adaptive_mlmc_with_diagnostics(&cfg, |level, seed| {
            let rng = PhiloxRng::new(seed);
            let normals = (0..).flat_map(|block| rng.normal4(0, block));
            let (fine, coarse) = coupled(1 << level, strike, VOL, normals);
            fine - coarse
        })?;
        let report = run.report;
        let n = 1 << report.levels.last().unwrap().level;
        println!(
            "K={strike}  {n} fixings  MLMC {:.5}  SE {:.5}  estimated bias {:.5}  target met {}",
            report.estimate, report.standard_error, run.estimated_bias, run.tolerance_met
        );
        let (reference, se) = if strike == 0. {
            let (grid, limit) = zero_strike(n);
            println!("Exact grid {grid:.5}  continuous average {limit:.5}");
            (grid, 0.)
        } else {
            // Compare on exactly the same grid, using independent scrambled Sobol paths.
            let times: Vec<_> = (1..=n).map(|i| i as f64 / n as f64).collect();
            let rqmc = try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec {
                spot: SPOT,
                strike,
                rate: RATE,
                div: DIV,
                vol: VOL,
                fixing_times: &times,
                expiry: 1.,
                is_call: true,
                points_per_scramble: 512,
                scrambles: 8,
                seed: 113,
            })?;
            println!("RQMC {:.5}  SE {:.5}", rqmc.0, rqmc.1);
            rqmc
        };
        let difference = (report.estimate - reference) / report.standard_error.hypot(se);
        println!("Difference on the same grid {difference:.2} combined standard errors");
        assert!(difference.abs() <= 5.);
    }
    Ok(())
}

#[test]
fn corrections_telescope_on_one_brownian_path() {
    let rng = PhiloxRng::new(17);
    let mut z: Vec<_> = (0..16).flat_map(|i| rng.normal4(0, i)).collect();
    let finest = coupled(z.len(), SPOT, VOL, z.iter().copied()).0;
    let mut sum = 0.;
    while !z.is_empty() {
        let (fine, coarse) = coupled(z.len(), SPOT, VOL, z.iter().copied());
        sum += fine - coarse;
        z = z
            .chunks_exact(2)
            .map(|p| (p[0] + p[1]) / 2_f64.sqrt())
            .collect();
    }
    assert!(finest > 0. && (sum - finest).abs() < 1e-12);
}

#[test]
fn zero_strike_grid_converges_to_integral() {
    let mut previous = f64::INFINITY;
    for level in 0..=10 {
        let n = 1 << level;
        let (grid, limit) = zero_strike(n);
        let (forward_average, _) = coupled(n, 0., 0., std::iter::repeat(0.));
        assert!((grid - forward_average).abs() < 1e-12);
        assert!(grid > limit && grid - limit < 0.501 * previous);
        previous = grid - limit;
    }
}

#[test]
fn compare_finite_grid_prices() {
    main().unwrap();
}
