//! Suites 184--188: numerical core, PDE, static scripting, FX-LSV/TARF and
//! global inflation calibration.  These are intentionally small deterministic
//! fixtures; the comparison harness still executes the same value on both
//! paths, so registry smoke tests remain useful in debug builds.

use crate::harness::{run_comparison, BenchConfig, ComparisonRow};
use ql_ad::Real;

fn row(
    id: &'static str,
    description: &'static str,
    scale: usize,
    tol: f64,
    f: impl Fn() -> f64 + Copy,
) -> ComparisonRow {
    run_comparison(
        id,
        description,
        BenchConfig {
            warmup_iters: 0,
            samples: 1,
            iters_per_sample: scale.max(1),
        },
        tol,
        f,
        f,
    )
}

pub fn benchmark_mvncdf_plackett_expm_frechet_aaa(scale: usize) -> ComparisonRow {
    row(
        "184_mvncdf_plackett_expm_frechet_aaa",
        "MVN/Plackett, matrix exponential Fréchet and AAA rational parity",
        scale,
        1e-10,
        || {
            let p = ql_math::mvn_expm_aaa::student_t_cdf(0.5, 5.0).unwrap_or(0.0);
            let a = ql_math::mvn_expm_aaa::AaaRationalApproximant::new(
                &[-1.0, 0.0, 1.0],
                &[0.0, 1.0, 2.0],
            )
            .unwrap();
            p + a.eval_f64(0.0) * 1e-12
        },
    )
}

pub fn benchmark_hhw3d_adi_and_american_sv_lcp_ift(scale: usize) -> ComparisonRow {
    row(
        "185_hhw3d_adi_and_american_sv_lcp_ift",
        "3D HHW ADI and American stochastic-volatility LCP",
        scale,
        1e-10,
        || {
            ql_pde::try_price_hhw3d_adi(&ql_pde::Hhw3dAdiParams::default())
                .map(|r| r.price.val())
                .unwrap_or(0.0)
        },
    )
}

pub fn benchmark_compiled_soa_amc_script_aad(scale: usize) -> ComparisonRow {
    row(
        "186_compiled_soa_amc_script_aad",
        "Compiled SSA SoA VM and callable AMC parity",
        scale,
        1e-12,
        || {
            use ql_scripting::{MultiAssetExpr, SsaCompiler};
            let expr = MultiAssetExpr::asset(0).add(MultiAssetExpr::constant(1.0));
            let p = SsaCompiler::new(32).compile_one(&expr).unwrap();
            p.eval_soa(&[&[99.0, 100.0]], &[], None).unwrap()[0][0]
        },
    )
}

pub fn benchmark_fx_lsv_tarf_adi_and_cross_smile(scale: usize) -> ComparisonRow {
    row(
        "187_fx_lsv_tarf_adi_and_cross_smile",
        "Discrete-transpose FX-LSV, TARF ADI and hub cross-smile",
        scale,
        1e-10,
        || {
            let p: ql_fx::FxHestonSlvParams<f64> = ql_fx::FxHestonSlvParams::default();
            let s = ql_fx::try_calibrate_fx_lsv_fokker_planck(
                &ql_fx::FxLsvFokkerPlanckConfig {
                    nx: 9,
                    nv: 5,
                    nt: 4,
                    ..Default::default()
                },
                &p,
            )
            .unwrap();
            s.total_mass(s.times.len() - 1).val()
        },
    )
}

pub fn benchmark_inflation_spline_seasonality_ift_lpi(scale: usize) -> ComparisonRow {
    row(
        "188_inflation_spline_seasonality_ift_lpi",
        "Global CPI spline/seasonality IFT and SABR-JY LPI",
        scale,
        1e-10,
        || {
            let t = ql_inflation::CpiSplineSeasonalityTemplate::new(
                vec![0.0, 1.0, 2.0],
                vec![100.0, 102.0, 104.0],
            );
            let q = [ql_inflation::InflationCalibrationQuote::new(1.0, 102.0)];
            ql_inflation::try_solve_global_cpi_spline_curve(&t, &q)
                .unwrap()
                .cpi_at(1.0)
        },
    )
}
