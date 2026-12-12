//! Rare continuous up-barrier knock-in comparing discrete endpoint monitoring
//! against conditional Brownian-bridge probabilities across plain MC,
//! randomized Burley-Sobol scrambles, and stratified Gaussian mixture IS.
//! Run with `cargo run -p ql-mc --example continuous_barrier_rare`.
use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
use ql_math::norm_cdf;
use ql_mc::{
    BridgeOrdering, CorrelationRootKind, DatedGaussianMixture, DatedLognormalPath,
    EquityBarrierDirection, EquityCovariance, EquityPathAsset, EquityPathError, EquityPathEstimate,
    EquityPathSampling, EquityPathScenario, EquitySamplingPlan, MultiAssetPathDriver, SobolFamily,
};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;

const LOG_BARRIER: f64 = 2.2;
const VARIANCE: f64 = 0.25;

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

fn exact_probabilities() -> (f64, f64) {
    let sigma = VARIANCE.sqrt();
    let discrete = norm_cdf((-LOG_BARRIER - 0.5 * VARIANCE) / sigma);
    let continuous =
        discrete + (-LOG_BARRIER).exp() * norm_cdf((-LOG_BARRIER + 0.5 * VARIANCE) / sigma);
    (discrete, continuous)
}

fn discrete_hit(s: EquityPathScenario<'_>) -> Result<f64, EquityPathError> {
    Ok(f64::from(s.increments()[0] >= LOG_BARRIER))
}

fn bridge_hit(s: EquityPathScenario<'_>) -> Result<f64, EquityPathError> {
    Ok(
        s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, LOG_BARRIER)?
            .hit,
    )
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
    exact_discrete: f64,
    exact_continuous: f64,
    plain_discrete: EquityPathEstimate,
    plain_bridge: EquityPathEstimate,
    rqmc_discrete: EquityPathEstimate,
    rqmc_bridge: EquityPathEstimate,
    stratified_discrete: EquityPathEstimate,
    stratified_bridge: EquityPathEstimate,
}

fn run_comparison() -> Result<Comparison, EquityPathError> {
    let path = market();
    let (exact_discrete, exact_continuous) = exact_probabilities();

    let plain = EquityPathSampling {
        paths: 16_384,
        driver: MultiAssetPathDriver::Philox { antithetic: false },
        seed: 43,
        qmc_skip: 0,
    };
    let rqmc = burley_scrambles(2_048, &[7, 19, 37, 53, 71, 89, 107, 131]);
    let shift_plan = burley_scrambles(2_048, &[11, 23, 41, 59, 73, 97]);
    let defensive_plan = burley_scrambles(1_024, &[17, 31, 47, 61]);
    let strata = [(shift_plan, &[4.6][..]), (defensive_plan, &[0.0][..])];

    Ok(Comparison {
        exact_discrete,
        exact_continuous,
        plain_discrete: path.estimate_scenarios(plain, discrete_hit)?,
        plain_bridge: path.estimate_scenarios(plain, bridge_hit)?,
        rqmc_discrete: path.estimate_scenarios(rqmc, discrete_hit)?,
        rqmc_bridge: path.estimate_scenarios(rqmc, bridge_hit)?,
        stratified_discrete: DatedGaussianMixture::estimate_stratified(
            &path,
            &strata,
            discrete_hit,
        )?,
        stratified_bridge: DatedGaussianMixture::estimate_stratified(&path, &strata, bridge_hit)?,
    })
}

fn main() -> Result<(), EquityPathError> {
    let r = run_comparison()?;
    println!(
        "Exact continuous {:.8e}    Exact discrete {:.8e}    16384 paths per estimator",
        r.exact_continuous, r.exact_discrete
    );
    for (label, est) in [
        ("plain MC   discrete", r.plain_discrete),
        ("plain MC   bridge", r.plain_bridge),
        ("RQMC       discrete", r.rqmc_discrete),
        ("RQMC       bridge", r.rqmc_bridge),
        ("strat IS   discrete", r.stratified_discrete),
        ("strat IS   bridge", r.stratified_bridge),
    ] {
        println!(
            "{label:22} {:.8e}    SE {:.3e}    paths {}",
            est.mean,
            est.standard_error.unwrap(),
            est.paths
        );
    }
    Ok(())
}

#[test]
fn stratified_brownian_bridge_recovers_rare_continuous_barrier() {
    let r = run_comparison().unwrap();
    let bridge_se = r.stratified_bridge.standard_error.unwrap();
    let disc_se = r.stratified_discrete.standard_error.unwrap();
    assert!(
        (r.stratified_bridge.mean - r.exact_continuous).abs() <= 4.0 * bridge_se,
        "bridge {:.8e} vs exact {:.8e} (se {:.3e})",
        r.stratified_bridge.mean,
        r.exact_continuous,
        bridge_se
    );
    assert!((r.stratified_bridge.mean - r.exact_continuous).abs() / r.exact_continuous < 0.01);
    assert!(
        (r.stratified_discrete.mean - r.exact_discrete).abs() <= 4.0 * disc_se,
        "discrete {:.8e} vs exact {:.8e} (se {:.3e})",
        r.stratified_discrete.mean,
        r.exact_discrete,
        disc_se
    );
    // Discrete endpoint monitoring underestimates the continuous barrier by more than half.
    assert!(r.stratified_discrete.mean < 0.55 * r.exact_continuous);
    // Stratified mixture IS with Brownian bridge achieves vastly tighter precision than plain MC.
    assert!(bridge_se < 0.05 * r.exact_continuous);
    main().unwrap();
}
