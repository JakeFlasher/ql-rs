//! Estimate P(E[X | Y] > 0) for Y ~ N(0.02, 0.10²), X | Y ~ N(Y, 1).
//! The inner variance is known and Y has no atom at the threshold.
//! Run with `cargo run -p ql-mc --example nested_mlmc`.
//! Shared-pilot variant of [Giles & Haji-Ali, Algorithm 1](https://arxiv.org/pdf/1802.05016#page=8).
use ql_math::norm_cdf;
use ql_mc::{
    MlmcConfig, PhiloxRng, adaptive_mlmc_with_cost, pilot_mlmc_with_cost,
    pilot_mlmc_with_work_limit,
};

const MU: f64 = 0.02;
const SD: f64 = 0.10;
const BASE: usize = 16;

fn first_pilot(level: usize) -> usize {
    if level == 1 {
        2 * BASE
    } else {
        (BASE << level) / 2
    }
}

// A search reaching the cap spends cap − first_pilot on its geometric
// sequence of pilots, then cap on the shared production sample.
fn max_work(level: usize) -> u64 {
    if level == 0 {
        return BASE as u64;
    }
    (2 * (BASE << (2 * level)) - first_pilot(level)) as u64
}

// Each call to sum takes a fresh block of n inner observations.
fn coupled(level: usize, mut sum: impl FnMut(usize) -> f64) -> (f64, f64) {
    if level == 0 {
        return (f64::from(sum(BASE) > 0.), BASE as f64);
    }
    let floor = BASE << level;
    let cap = BASE << (2 * level);
    let mut coarse = if level == 1 { BASE } else { 0 };
    let mut n = first_pilot(level);
    let mut work = 0;
    while n < cap {
        let distance = sum(n).abs() / n as f64;
        work += n;
        // r = 1.5, confidence factor 2. At a shared pilot size the
        // required count grows with the cap, so coarse stops first or ties.
        let enough = |limit: usize| {
            let m = limit as f64;
            distance * m.sqrt() >= 2. * (m / n as f64).powf(2. / 3.)
        };
        if coarse == 0 && (n == cap / 4 || enough(cap / 4)) {
            coarse = n;
        }
        if n >= floor && enough(cap) {
            break;
        }
        n *= 2;
    }
    // Conditional on Y and the pilots, each group has the previous
    // level's production law. Their union supplies the fine mean.
    if n == coarse {
        return (0., work as f64);
    }
    let groups = n / coarse;
    let mut total = 0.;
    let mut positives = 0.;
    for _ in 0..groups {
        let block = sum(coarse);
        total += block;
        positives += f64::from(block > 0.);
    }
    let correction = f64::from(total > 0.) - positives / groups as f64;
    (correction, (work + n) as f64)
}

fn sample(level: usize, seed: u64) -> (f64, f64) {
    let rng = PhiloxRng::new(seed);
    let y = MU + SD * rng.normal4(0, 0)[0];
    let mut block = 0;
    coupled(level, |n| {
        block += 1;
        n as f64 * y
            + (0..n as u32 / 4)
                .flat_map(|i| rng.normal4(block, i))
                .sum::<f64>()
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = MlmcConfig {
        tolerance: 0.012,
        max_level: 5,
        min_samples: 512,
        seed: 42,
    };
    let run = adaptive_mlmc_with_cost(&cfg, sample)?;
    println!(
        "Probability {:.6}  sampling SE {:.6}  estimated bias {:.6}  exact {:.6}",
        run.report.estimate,
        run.report.standard_error,
        run.estimated_bias,
        norm_cdf(MU / SD)
    );
    for level in run.report.levels {
        println!(
            "Level {}  samples {}  mean inner draws {:.1}",
            level.level, level.samples, level.cost
        );
    }
    // Fix the finest level and reserve independent draws for estimation.
    let split = pilot_mlmc_with_cost(4, 128, 12_000_000., 43, sample)?;
    println!(
        "Level 4 probability {:.6}  sampling SE {:.6}  planned draws {:.0}  actual {:.0}",
        split.production.estimate,
        split.production.standard_error,
        split.planned_work,
        split.pilot.work + split.production.work
    );
    let limits = [0, 1, 2, 3, 4].map(max_work);
    let capped = pilot_mlmc_with_work_limit(&limits, 128, 12_000_000, 43, |l, key| {
        let (y, cost) = sample(l, key);
        (y, cost as u64)
    })?;
    // The base payoff lies in [0,1]. Differences of indicators lie in [-1,1].
    let radius = capped.sampling_radius(&[1., 2., 2., 2., 2.], 0.05)?;
    println!(
        "Level 4 probability {:.6}  95% sampling radius {:.6}  reserved draws {:.0}  actual {:.0}",
        capped.production.estimate,
        radius,
        capped.planned_work,
        capped.pilot.work + capped.production.work
    );
    Ok(())
}

#[test]
fn shared_pilots_and_antithetic_groups() {
    // Zero pilots force both searches to reach their caps.
    for l in 0..=5 {
        assert_eq!(coupled(l, |_| 0.).1, max_work(l) as f64);
    }
    // At level two, distant pilots stop at 32 and 64. Near zero both
    // hit their caps (64 and 256), sharing the pilot of size 64.
    let mut far = [32., 64., -1., 2.].into_iter();
    assert_eq!(coupled(2, |_| far.next().unwrap()), (0.5, 160.));
    // A tie cancels exactly, so no production samples are needed.
    let mut tie = [0., 64.].into_iter();
    assert_eq!(coupled(2, |_| tie.next().unwrap()), (0., 96.));
    let mut near = [0., 0., 0., -3., 1., 1., 1.].into_iter();
    assert_eq!(coupled(2, |_| near.next().unwrap()), (-0.75, 480.));
}

#[test]
fn base_level_matches_noisy_gaussian_probability() {
    let exact = norm_cdf(MU / (SD * SD + 1. / BASE as f64).sqrt());
    let count = 8192;
    let mean = (0..count).map(|seed| sample(0, seed).0).sum::<f64>() / count as f64;
    assert!((mean - exact).abs() < 4. * (exact * (1. - exact) / count as f64).sqrt());
}
