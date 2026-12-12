//! One-year unit cash digital call under GBM, with spot and strike both one.
//! Run with `cargo run -p ql-mc --example digital_mlmc`.
//! [Giles §3.5, (11)–(12)](https://people.maths.ox.ac.uk/gilesm/files/mcqmc06.pdf#page=13).
use ql_math::norm_cdf;
use ql_mc::{
    MlmcConfig, MonteCarloMoments, PhiloxRng, SampleError, adaptive_mlmc_with_diagnostics,
};

const RATE: f64 = 0.05;
const VOL: f64 = 0.2;

fn normals(seed: u64) -> impl Iterator<Item = f64> {
    let rng = PhiloxRng::new(seed);
    (0..).flat_map(move |block| rng.normal4(0, block))
}

struct Payoffs {
    fine: f64,
    coarse: f64,
    raw_difference: f64,
}

fn coupled(level: usize, vol: f64, mut z: impl Iterator<Item = f64>) -> Payoffs {
    let n = 1_usize << level;
    let h = 1. / n as f64;
    let sqrt_h = h.sqrt();
    let mut dw = || sqrt_h * z.next().unwrap();
    let milstein = |s: f64, dt, w| s * (1. + RATE * dt + vol * w + 0.5 * vol * vol * (w * w - dt));
    let (mut fine, mut coarse) = (1., 1.);
    for _ in 1..n / 2 {
        let (a, b) = (dw(), dw());
        fine = milstein(milstein(fine, h, a), h, b);
        coarse = milstein(coarse, 2. * h, a + b);
    }
    // Freeze the Euler coefficients at the start of each final step. The
    // first half of the coarse step is already known on the fine path.
    let mut first = 0.;
    if level > 0 {
        first = dw();
        fine = milstein(fine, h, first);
    }
    let last = dw();
    let finish = |s: f64, dt: f64, known: f64| {
        let excess = s * (1. + RATE * dt + vol * known) - 1.;
        let raw = f64::from(excess + vol * s * last > 0.);
        let sd = (vol * s).abs() * sqrt_h;
        let conditional = if sd == 0. { raw } else { norm_cdf(excess / sd) };
        (conditional, raw)
    };
    let (fine, raw_fine) = finish(fine, h, 0.);
    let (coarse, raw_coarse) = if level == 0 {
        (0., 0.)
    } else {
        finish(coarse, 2. * h, first)
    };
    let discount = (-RATE).exp();
    Payoffs {
        fine: discount * fine,
        coarse: discount * coarse,
        raw_difference: discount * (raw_fine - raw_coarse),
    }
}

fn variance_ratio(level: usize) -> Result<f64, SampleError> {
    // Raw indicators rarely disagree. Compare on a larger fixed sample.
    let mut raw = MonteCarloMoments::default();
    let mut smooth = MonteCarloMoments::default();
    for seed in 0..32768 {
        let p = coupled(level, VOL, normals(seed));
        raw.push(p.raw_difference)?;
        smooth.push(p.fine - p.coarse)?;
    }
    Ok((raw.estimate()?.1 / smooth.estimate()?.1).powi(2))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = MlmcConfig {
        tolerance: 2e-4,
        max_level: 8,
        min_samples: 1024,
        seed: 42,
    };
    let run = adaptive_mlmc_with_diagnostics(&cfg, |level, seed| {
        let p = coupled(level, VOL, normals(seed));
        p.fine - p.coarse
    })?;
    let exact = (-RATE).exp() * norm_cdf((RATE - 0.5 * VOL * VOL) / VOL);
    println!(
        "MLMC {:.7}  sampling SE {:.7}  estimated weak bias {:.7}  target met {}",
        run.report.estimate, run.report.standard_error, run.estimated_bias, run.tolerance_met
    );
    println!("Continuous GBM {exact:.7}");

    let ratio = variance_ratio(4)?;
    println!("Level 4 raw / conditional correction variance {ratio:.1}x");
    Ok(())
}

#[test]
fn coarse_conditional_mean_matches_previous_level() {
    // Averaging over the shared half-step restores the standalone coarse law.
    for level in [1, 4] {
        let mut gap = MonteCarloMoments::default();
        for seed in 0..8192 {
            let p = coupled(level, VOL, normals(seed));
            let mut z = normals(seed);
            let paired = std::iter::from_fn(move || Some((z.next()? + z.next()?) / 2_f64.sqrt()));
            let previous = coupled(level - 1, VOL, paired);
            gap.push(p.coarse - previous.fine).unwrap();
        }
        let (mean, se) = gap.estimate().unwrap();
        assert!(se > 0. && mean.abs() < 5. * se);
    }
}

#[test]
fn deterministic_in_the_money_call_has_zero_corrections() {
    for level in 0..=4 {
        let p = coupled(level, 0., normals(17));
        assert_eq!(p.fine, (-RATE).exp());
        assert_eq!(p.coarse, if level == 0 { 0. } else { p.fine });
        assert_eq!(p.raw_difference, p.fine - p.coarse);
    }
}

#[test]
fn conditioning_reduces_correction_variance() {
    assert!(variance_ratio(4).unwrap() > 1.);
}
