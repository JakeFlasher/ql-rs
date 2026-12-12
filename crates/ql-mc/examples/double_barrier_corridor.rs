//! Continuous two-sided corridor knock-in and double-no-touch survival comparing
//! discrete endpoint monitoring against Jacobi-dual Brownian-bridge probabilities
//! across plain MC, randomized Burley-Sobol scrambles, and two-wing stratified
//! Gaussian mixture importance sampling.
//! Run with `cargo run -p ql-mc --example double_barrier_corridor`.
use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
use ql_math::norm_cdf;
use ql_mc::{
    BridgeOrdering, CorrelationRootKind, DatedGaussianMixture, DatedLognormalPath,
    EquityCovariance, EquityPathAsset, EquityPathError, EquityPathEstimate, EquityPathSampling,
    EquityPathScenario, EquitySamplingPlan, MultiAssetPathDriver, SobolFamily,
};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;

const VARIANCE: f64 = 0.25;
const WIDE_LOWER: f64 = -2.0;
const WIDE_UPPER: f64 = 2.0;
const TIGHT_LOWER: f64 = -0.35;
const TIGHT_UPPER: f64 = 0.40;

fn market() -> DatedLognormalPath {
    let t = Date::from_ymd(2025, 1, 2).unwrap();
    let end = t.add_days(360);
    let index = Index::price_index("S", Arc::new(BitsetCalendar::null_calendar())).unwrap();
    let flat = D::new(t, DayCounter::Act360, vec![(end, 1.0)]).unwrap();
    let variance = V::new(t, DayCounter::Act360, vec![(end, VARIANCE)]).unwrap();
    DatedLognormalPath::new(
        t,
        &[end],
        &flat,
        &[EquityPathAsset {
            index: &index,
            quote_unit: "USD",
            spot: 1.0,
            carry: &flat,
            variance: &variance,
        }],
        EquityCovariance::CommonClock(&[(end, vec![vec![1.0]])]),
        CorrelationRootKind::Cholesky,
    )
    .unwrap()
}

/// Exact continuous double-barrier survival for zero-carry lognormal motion
/// (`mu * T = -0.5 * v`, `theta = -0.5`), evaluated via Fourier eigenfunctions.
fn exact_continuous_survival(lower: f64, upper: f64, v: f64) -> f64 {
    let h = upper - lower;
    let pi = std::f64::consts::PI;
    let theta = -0.5;
    let pre = (2.0 / h) * (theta * lower - 0.5 * theta * theta * v).exp();
    let exp_th = (theta * h).exp();
    let mut sum = 0.0;
    for n in 1_u32..=80 {
        let nf = f64::from(n);
        let omega = nf * pi / h;
        let decay = (-0.5 * omega * omega * v).exp();
        if decay == 0.0 {
            break;
        }
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        sum += decay * (-nf * pi * lower / h).sin() * (omega * (1.0 - sign * exp_th))
            / (theta * theta + omega * omega);
    }
    pre * sum
}

fn exact_discrete_survival(lower: f64, upper: f64, v: f64) -> f64 {
    let sigma = v.sqrt();
    let mu_t = -0.5 * v;
    norm_cdf((upper - mu_t) / sigma) - norm_cdf((lower - mu_t) / sigma)
}

fn burley_scrambles(paths_per_net: usize, seeds: &'static [u32]) -> EquitySamplingPlan<'static> {
    EquitySamplingPlan::Scrambles {
        per_net: EquityPathSampling {
            paths: paths_per_net,
            driver: MultiAssetPathDriver::BurleyBridge {
                family: SobolFamily::Jaeckel,
                ordering: BridgeOrdering::Diagonal,
                direction_seed: 2,
                scramble_seed: 0,
            },
            seed: 43,
            qmc_skip: 0,
        },
        seeds,
    }
}

struct Comparison {
    exact_wide_discrete_hit: f64,
    exact_wide_continuous_hit: f64,
    plain_wide_bridge_hit: EquityPathEstimate,
    rqmc_wide_bridge_hit: EquityPathEstimate,
    strat_wide_discrete_hit: EquityPathEstimate,
    strat_wide_bridge_hit: EquityPathEstimate,
    exact_tight_discrete_surv: f64,
    exact_tight_continuous_surv: f64,
    rqmc_tight_discrete_surv: EquityPathEstimate,
    rqmc_tight_bridge_surv: EquityPathEstimate,
}

fn run_comparison() -> Result<Comparison, EquityPathError> {
    let path = market();
    let exact_wide_discrete_hit = 1.0 - exact_discrete_survival(WIDE_LOWER, WIDE_UPPER, VARIANCE);
    let exact_wide_continuous_hit =
        1.0 - exact_continuous_survival(WIDE_LOWER, WIDE_UPPER, VARIANCE);
    let exact_tight_discrete_surv = exact_discrete_survival(TIGHT_LOWER, TIGHT_UPPER, VARIANCE);
    let exact_tight_continuous_surv = exact_continuous_survival(TIGHT_LOWER, TIGHT_UPPER, VARIANCE);

    let plain = EquityPathSampling {
        paths: 16_384,
        driver: MultiAssetPathDriver::Philox { antithetic: false },
        seed: 43,
        qmc_skip: 0,
    };
    let rqmc = burley_scrambles(2_048, &[7, 19, 37, 53, 71, 89, 107, 131]);
    let up_plan = burley_scrambles(1_024, &[11, 23, 41, 59, 73, 97]);
    let down_plan = burley_scrambles(1_024, &[13, 29, 43, 67, 79, 101]);
    let defensive_plan = burley_scrambles(1_024, &[17, 31, 47, 61]);
    let strata = [
        (up_plan, &[4.2][..]),
        (down_plan, &[-3.8][..]),
        (defensive_plan, &[0.0][..]),
    ];

    let wide_discrete_hit = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        let x = s.increments()[0];
        Ok(f64::from(x <= WIDE_LOWER || x >= WIDE_UPPER))
    };
    let wide_bridge_hit = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        Ok(
            s.double_log_barrier_probabilities(0..1, 0, WIDE_LOWER, WIDE_UPPER)?
                .hit,
        )
    };
    let tight_discrete_surv = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        let x = s.increments()[0];
        Ok(f64::from(x > TIGHT_LOWER && x < TIGHT_UPPER))
    };
    let tight_bridge_surv = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        Ok(
            s.double_log_barrier_probabilities(0..1, 0, TIGHT_LOWER, TIGHT_UPPER)?
                .survival,
        )
    };

    Ok(Comparison {
        exact_wide_discrete_hit,
        exact_wide_continuous_hit,
        plain_wide_bridge_hit: path.estimate_scenarios(plain, wide_bridge_hit)?,
        rqmc_wide_bridge_hit: path.estimate_scenarios(rqmc, wide_bridge_hit)?,
        strat_wide_discrete_hit: DatedGaussianMixture::estimate_stratified(
            &path,
            &strata,
            wide_discrete_hit,
        )?,
        strat_wide_bridge_hit: DatedGaussianMixture::estimate_stratified(
            &path,
            &strata,
            wide_bridge_hit,
        )?,
        exact_tight_discrete_surv,
        exact_tight_continuous_surv,
        rqmc_tight_discrete_surv: path.estimate_scenarios(rqmc, tight_discrete_surv)?,
        rqmc_tight_bridge_surv: path.estimate_scenarios(rqmc, tight_bridge_surv)?,
    })
}

fn main() -> Result<(), EquityPathError> {
    let r = run_comparison()?;
    println!(
        "Wide corridor [{WIDE_LOWER}, {WIDE_UPPER}] knock-in (Kelvin branch, H^2/dv = 64 >= pi)"
    );
    println!(
        "  Exact continuous {:.8e}    Exact discrete {:.8e}",
        r.exact_wide_continuous_hit, r.exact_wide_discrete_hit
    );
    for (label, est) in [
        ("plain MC  bridge", r.plain_wide_bridge_hit),
        ("RQMC      bridge", r.rqmc_wide_bridge_hit),
        ("2-wing IS discrete", r.strat_wide_discrete_hit),
        ("2-wing IS bridge", r.strat_wide_bridge_hit),
    ] {
        println!(
            "  {label:20} {:.8e}    SE {:.3e}    paths {}",
            est.mean,
            est.standard_error.unwrap(),
            est.paths
        );
    }

    println!(
        "\nTight corridor [{TIGHT_LOWER}, {TIGHT_UPPER}] double-no-touch (Fourier dual, H^2/dv = 2.25 < pi)"
    );
    println!(
        "  Exact continuous {:.8e}    Exact discrete {:.8e}",
        r.exact_tight_continuous_surv, r.exact_tight_discrete_surv
    );
    for (label, est) in [
        ("RQMC      discrete", r.rqmc_tight_discrete_surv),
        ("RQMC      bridge", r.rqmc_tight_bridge_surv),
    ] {
        println!(
            "  {label:20} {:.8e}    SE {:.3e}    paths {}",
            est.mean,
            est.standard_error.unwrap(),
            est.paths
        );
    }
    Ok(())
}

#[test]
fn double_barrier_corridor_recovers_rare_knock_in_and_tight_double_no_touch() {
    let r = run_comparison().unwrap();

    let wide_se = r.strat_wide_bridge_hit.standard_error.unwrap();
    assert!(
        (r.strat_wide_bridge_hit.mean - r.exact_wide_continuous_hit).abs() <= 4.0 * wide_se,
        "wide bridge {:.8e} vs exact {:.8e} (se {:.3e})",
        r.strat_wide_bridge_hit.mean,
        r.exact_wide_continuous_hit,
        wide_se
    );
    assert!(
        (r.strat_wide_bridge_hit.mean - r.exact_wide_continuous_hit).abs()
            / r.exact_wide_continuous_hit
            < 0.01
    );
    assert!(r.strat_wide_discrete_hit.mean < 0.55 * r.exact_wide_continuous_hit);
    assert!(wide_se < 0.05 * r.exact_wide_continuous_hit);

    let tight_se = r.rqmc_tight_bridge_surv.standard_error.unwrap();
    assert!(
        (r.rqmc_tight_bridge_surv.mean - r.exact_tight_continuous_surv).abs() <= 4.0 * tight_se,
        "tight bridge {:.8e} vs exact {:.8e} (se {:.3e})",
        r.rqmc_tight_bridge_surv.mean,
        r.exact_tight_continuous_surv,
        tight_se
    );
    assert!(
        (r.rqmc_tight_bridge_surv.mean - r.exact_tight_continuous_surv).abs()
            / r.exact_tight_continuous_surv
            < 0.01
    );
    // Discrete endpoint monitoring severely overestimates tight double-no-touch survival.
    assert!(r.rqmc_tight_discrete_surv.mean > 3.0 * r.exact_tight_continuous_surv);
    main().unwrap();
}
