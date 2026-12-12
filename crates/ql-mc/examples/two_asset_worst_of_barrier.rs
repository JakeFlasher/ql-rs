//! Continuous two-asset correlated worst-of knock-out survival and rare joint knock-in
//! pricing comparing discrete endpoint monitoring against Iyengar–Metzler /
//! Carslaw–Sommerfeld 2D planar-wedge Brownian-bridge probabilities across RQMC
//! Burley-Sobol scrambles and two-wing stratified Gaussian mixture importance sampling.
//! Run with `cargo run -p ql-mc --example two_asset_worst_of_barrier`.
use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
use ql_math::bivariate_normal_cdf;
use ql_mc::{
    BridgeOrdering, CorrelationRootKind, DatedGaussianMixture, DatedLognormalPath,
    EquityBarrierDirection, EquityCovariance, EquityPathAsset, EquityPathError, EquityPathEstimate,
    EquityPathSampling, EquityPathScenario, EquitySamplingPlan, MultiAssetPathDriver, SobolFamily,
};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;

const VAR_0: f64 = 0.16;
const VAR_1: f64 = 0.25;
const RHO: f64 = 0.60;
const TIGHT_BARRIERS: [f64; 2] = [-0.36, -0.45];
const RARE_BARRIERS: [f64; 2] = [-1.80, -2.25];

/// Driftless log-spot market (`carry` log-discount `+0.5 * V_k` cancels `-0.5 * V_k` convexity)
/// so continuous 2D survival admits the exact closed-form Iyengar (1985) / Metzler (2010)
/// planar-wedge eigenfunction series.
fn driftless_two_asset_market(rho: f64) -> DatedLognormalPath {
    let t = Date::from_ymd(2025, 1, 2).unwrap();
    let end = t.add_days(360);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let idx0 = Index::price_index("S0", Arc::clone(&cal)).unwrap();
    let idx1 = Index::price_index("S1", cal).unwrap();
    let fund = D::new(t, DayCounter::Act360, vec![(end, 1.0)]).unwrap();
    let carry0 = D::from_log_discounts(t, DayCounter::Act360, vec![(end, 0.5 * VAR_0)]).unwrap();
    let carry1 = D::from_log_discounts(t, DayCounter::Act360, vec![(end, 0.5 * VAR_1)]).unwrap();
    let var0 = V::new(t, DayCounter::Act360, vec![(end, VAR_0)]).unwrap();
    let var1 = V::new(t, DayCounter::Act360, vec![(end, VAR_1)]).unwrap();
    let corr = [(end, vec![vec![1.0, rho], vec![rho, 1.0]])];
    DatedLognormalPath::new(
        t,
        &[end],
        &fund,
        &[
            EquityPathAsset {
                index: &idx0,
                quote_unit: "USD",
                spot: 1.0,
                carry: &carry0,
                variance: &var0,
            },
            EquityPathAsset {
                index: &idx1,
                quote_unit: "USD",
                spot: 1.0,
                carry: &carry1,
                variance: &var1,
            },
        ],
        EquityCovariance::CommonClock(&corr),
        CorrelationRootKind::Cholesky,
    )
    .unwrap()
}

fn ln_gamma_positive(z: f64) -> f64 {
    // Lanczos g = 7 reflection-free positive approximation (~15 digits on z > 0).
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z_m1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_m1 + (i as f64));
    }
    let t = z_m1 + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (z_m1 + 0.5) * t.ln() - t + x.ln()
}

/// Exact unconditional continuous 2D survival probability for driftless correlated
/// Brownian motion with down-barriers `barriers = [b0 < 0, b1 < 0]` (Iyengar 1985; Metzler 2010).
fn exact_iyengar_metzler_survival(barriers: [f64; 2], vars: [f64; 2], rho: f64) -> f64 {
    let h0 = -barriers[0] / vars[0].sqrt();
    let h1 = -barriers[1] / vars[1].sqrt();
    let sin_beta = (1.0 - rho * rho).sqrt();
    let beta = (-rho).acos();
    let ux = (h0 - rho * h1) / sin_beta;
    let uy = h1;
    let r0 = ux.hypot(uy);
    let theta0 = uy.atan2(ux);
    let w = 0.5 * r0 * r0;
    let ln_w = w.ln();

    let mut total = 0.0;
    for k in 0_u32..120 {
        let n = 2 * k + 1;
        let nf = f64::from(n);
        let nu = nf * std::f64::consts::PI / beta;
        let mut radial = 0.0;
        let mut term = (0.5 * nu * ln_w - w + ln_gamma_positive(0.5 * nu + 1.0)
            - ln_gamma_positive(nu + 1.0))
        .exp();
        for m in 0_u32..400 {
            radial += term;
            let mf = f64::from(m);
            let next = term * w * (0.5 * nu + mf + 1.0) / ((mf + 1.0) * (nu + mf + 1.0));
            if next <= 1e-16 * radial && mf > w {
                break;
            }
            term = next;
        }
        let contrib = (4.0 / std::f64::consts::PI) * (nu * theta0).sin() / nf * radial;
        total += contrib;
        if radial < 1e-16 * total.abs() && k >= 4 {
            break;
        }
    }
    total.clamp(0.0, 1.0)
}

fn exact_discrete_down_survival(barriers: [f64; 2], vars: [f64; 2], rho: f64) -> f64 {
    let h0 = -barriers[0] / vars[0].sqrt();
    let h1 = -barriers[1] / vars[1].sqrt();
    // P(Z0 > -h0, Z1 > -h1) = P(-Z0 < h0, -Z1 < h1) with Corr(-Z0, -Z1) = rho.
    bivariate_normal_cdf(h0, h1, rho)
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

struct WorstOfComparison {
    exact_tight_continuous_surv: f64,
    exact_tight_discrete_surv: f64,
    rqmc_tight_discrete_surv: EquityPathEstimate,
    rqmc_tight_bridge_surv: EquityPathEstimate,
    exact_rare_continuous_hit: f64,
    exact_rare_discrete_hit: f64,
    strat_rare_discrete_hit: EquityPathEstimate,
    strat_rare_bridge_hit: EquityPathEstimate,
}

fn run_comparison() -> Result<WorstOfComparison, EquityPathError> {
    let path = driftless_two_asset_market(RHO);
    let dirs = [EquityBarrierDirection::Down, EquityBarrierDirection::Down];

    let exact_tight_continuous_surv =
        exact_iyengar_metzler_survival(TIGHT_BARRIERS, [VAR_0, VAR_1], RHO);
    let exact_tight_discrete_surv =
        exact_discrete_down_survival(TIGHT_BARRIERS, [VAR_0, VAR_1], RHO);

    let rqmc = burley_scrambles(2048, &[11, 29, 47, 71, 97, 113, 137, 163]);
    let tight_discrete = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        let l = s.increments();
        Ok(f64::from(
            l[0] > TIGHT_BARRIERS[0] && l[1] > TIGHT_BARRIERS[1],
        ))
    };
    let tight_bridge = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        Ok(
            s.two_asset_log_barrier_probabilities(0..1, [0, 1], dirs, TIGHT_BARRIERS)?
                .survival,
        )
    };

    let exact_rare_continuous_hit =
        1.0 - exact_iyengar_metzler_survival(RARE_BARRIERS, [VAR_0, VAR_1], RHO);
    let exact_rare_discrete_hit =
        1.0 - exact_discrete_down_survival(RARE_BARRIERS, [VAR_0, VAR_1], RHO);

    // Cholesky factors: Z_asset0 = z0, Z_asset1 = rho * z0 + sqrt(1 - rho^2) * z1.
    // Wing 0 shifts z0 -> -4.5 (targeting asset 0 barrier -1.80 / 0.4 = -4.5 sigma);
    // Wing 1 shifts (z0, z1) -> (-4.5 * rho, -4.5 * sqrt(1 - rho^2)) (targeting asset 1 barrier).
    let sin_beta = (1.0 - RHO * RHO).sqrt();
    let wing0_shift = [-4.5, 0.0];
    let wing1_shift = [-4.5 * RHO, -4.5 * sin_beta];
    let def_shift = [0.0, 0.0];
    let wing0_plan = burley_scrambles(1024, &[101, 103, 107, 109, 113, 127, 131, 137]);
    let wing1_plan = burley_scrambles(1024, &[211, 223, 227, 229, 233, 239, 241, 251]);
    let def_plan = burley_scrambles(512, &[307, 311, 313, 317, 331, 337, 347, 349]);
    let strata = [
        (wing0_plan, wing0_shift.as_slice()),
        (wing1_plan, wing1_shift.as_slice()),
        (def_plan, def_shift.as_slice()),
    ];

    let rare_discrete_hit = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        let l = s.increments();
        Ok(f64::from(
            l[0] <= RARE_BARRIERS[0] || l[1] <= RARE_BARRIERS[1],
        ))
    };
    let rare_bridge_hit = |s: EquityPathScenario<'_>| -> Result<f64, EquityPathError> {
        Ok(
            s.two_asset_log_barrier_probabilities(0..1, [0, 1], dirs, RARE_BARRIERS)?
                .hit,
        )
    };

    Ok(WorstOfComparison {
        exact_tight_continuous_surv,
        exact_tight_discrete_surv,
        rqmc_tight_discrete_surv: path.estimate_scenarios(rqmc, tight_discrete)?,
        rqmc_tight_bridge_surv: path.estimate_scenarios(rqmc, tight_bridge)?,
        exact_rare_continuous_hit,
        exact_rare_discrete_hit,
        strat_rare_discrete_hit: DatedGaussianMixture::estimate_stratified(
            &path,
            &strata,
            rare_discrete_hit,
        )?,
        strat_rare_bridge_hit: DatedGaussianMixture::estimate_stratified(
            &path,
            &strata,
            rare_bridge_hit,
        )?,
    })
}

fn main() -> Result<(), EquityPathError> {
    let r = run_comparison()?;
    println!(
        "Tight two-asset worst-of survival (rho = {RHO:.2}, barriers = {:?})",
        TIGHT_BARRIERS
    );
    println!(
        "  Exact continuous {:.8e}    Exact discrete {:.8e}",
        r.exact_tight_continuous_surv, r.exact_tight_discrete_surv
    );
    for (label, est) in [
        ("RQMC      discrete", r.rqmc_tight_discrete_surv),
        ("RQMC      2D bridge", r.rqmc_tight_bridge_surv),
    ] {
        println!(
            "  {label:20} {:.8e}    SE {:.3e}    paths {}",
            est.mean,
            est.standard_error.unwrap(),
            est.paths
        );
    }

    println!(
        "\nRare two-asset joint knock-in (rho = {RHO:.2}, barriers = {:?})",
        RARE_BARRIERS
    );
    println!(
        "  Exact continuous {:.8e}    Exact discrete {:.8e}",
        r.exact_rare_continuous_hit, r.exact_rare_discrete_hit
    );
    for (label, est) in [
        ("2-wing IS discrete", r.strat_rare_discrete_hit),
        ("2-wing IS 2D bridge", r.strat_rare_bridge_hit),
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
fn two_asset_worst_of_barrier_recovers_iyengar_metzler_survival_and_rare_knock_in() {
    let r = run_comparison().unwrap();

    let tight_se = r.rqmc_tight_bridge_surv.standard_error.unwrap();
    assert!(
        (r.rqmc_tight_bridge_surv.mean - r.exact_tight_continuous_surv).abs() <= 4.0 * tight_se,
        "tight 2D bridge {:.8e} vs exact {:.8e} (se {:.3e})",
        r.rqmc_tight_bridge_surv.mean,
        r.exact_tight_continuous_surv,
        tight_se
    );
    assert!(
        (r.rqmc_tight_bridge_surv.mean - r.exact_tight_continuous_surv).abs()
            / r.exact_tight_continuous_surv
            < 0.01
    );
    // Discrete endpoint monitoring materially overestimates tight worst-of survival (~1.5x).
    assert!(r.rqmc_tight_discrete_surv.mean > 1.45 * r.exact_tight_continuous_surv);

    let rare_se = r.strat_rare_bridge_hit.standard_error.unwrap();
    assert!(
        (r.strat_rare_bridge_hit.mean - r.exact_rare_continuous_hit).abs() <= 4.0 * rare_se,
        "rare 2D bridge {:.8e} vs exact {:.8e} (se {:.3e})",
        r.strat_rare_bridge_hit.mean,
        r.exact_rare_continuous_hit,
        rare_se
    );
    assert!(
        (r.strat_rare_bridge_hit.mean - r.exact_rare_continuous_hit).abs()
            / r.exact_rare_continuous_hit
            < 0.015
    );
    // Discrete endpoint monitoring misses ~half of continuous boundary excursions.
    assert!(r.strat_rare_discrete_hit.mean < 0.60 * r.exact_rare_continuous_hit);
    main().unwrap();
}
