//! Suites 168–172: composite B-spline/step/turn multi-curve IFT Cross-Gamma,
//! diamond-forest & magic-strike & shifted ZABR Dupire PDE, optimal angled-contour
//! & certified COS option strips, 4-factor PDV joint SPX/VIX & rough OU spillover,
//! and 2F Cheyette / randomized Hull-White / affine `JCIR++` RFR derivatives.

use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison_ordered};
use ql_ad::{Dual, Dual2, Real};
use ql_curves::{
    CompositeCurveTemplate, CompositeDiscountCurve, CompositeInstrumentSpec, DiscountCurve,
    GlobalCurveSolverConfig, MultiCurveStageSpec, StageCurveEntry, TurnWindowSpec,
    YieldTermStructure, solve_chained_multicurve_system,
};
use ql_models::{
    BatesParams, CertifiedCosConfig, FourFactorPdvParams, FourFactorPdvState, HestonParams,
    MultivariateRoughOuParams, OptimalContourConfig, PdvPricingConfig,
    mfou_cross_covariance_and_spillover, price_optimal_contour_strip, price_pdv_spx_vix_joint,
    try_certified_cos_price_strip,
};
use ql_rates::{
    AffineRfrOptionKind, Cheyette2FLocalVol, CirPlusPlusJumpProcess, RandomizedHullWhite,
    SwaptionSmileStripSpec, explicit_cheyette_2f_local_variance, price_affine_rfr_caplet_strip,
    price_rhw_swaption_strip,
};
use ql_time::{Date, DayCounter};
use ql_vol::{
    Bergomi2FDiamondModel, ForestPolynomialTable, MagicSwapKind, ZabrFullParams,
    evaluate_forest_implied_vol, solve_magic_strike_swap, solve_zabr_dupire_smile,
};
use std::hint::black_box;

// ============================================================================
// Suite 168: Composite Log-Discount B-Spline + Step + Turn XCCY IFT Cross-Gamma
// ============================================================================

fn regular_schedule(maturity: f64, freq_per_year: usize) -> (Vec<f64>, Vec<f64>) {
    let dt = 1.0 / (freq_per_year as f64);
    let n = (maturity * (freq_per_year as f64)).round() as usize;
    let times: Vec<f64> = (1..=n).map(|i| (i as f64) * dt).collect();
    let accruals = vec![dt; n];
    (times, accruals)
}

struct CompositeFixture {
    quotes: Vec<f64>,
    active_quotes: Vec<usize>,
    cross_pairs: Vec<(usize, usize)>,
    wide: bool,
}

fn composite_fixture(wide: bool) -> CompositeFixture {
    if wide {
        // 2-stage 4-curve system (15 quotes: 6 USD SOFR + FOMC + Turn + OIS;
        // 9 EUR ESTR + EURIBOR 6M + FX Fwd + MtM & Const XCCY).
        let quotes = vec![
            // Stage 0: USD SOFR (1 Depo, 1 FOMC FRA, 1 Turn, 3 OIS)
            0.0430, 0.0405, 0.0455, 0.0385, 0.0370, 0.0380,
            // Stage 1: EUR ESTR OIS (3) + EURIBOR 6M TenorIborSwap (3) + FX/XCCY (3)
            0.0250, 0.0240, 0.0255, 0.0270, 0.0265, 0.0280, 0.0092, -0.0018, -0.0024,
        ];
        let active_quotes = (0..quotes.len()).collect();
        let cross_pairs = vec![(1, 13), (2, 12), (4, 13), (5, 14)];
        CompositeFixture {
            quotes,
            active_quotes,
            cross_pairs,
            wide,
        }
    } else {
        // Compact 3-stage 9-parameter system for < 50 ms debug verification.
        let quotes = vec![
            0.0430, 0.0380, 0.0390, 0.0250, 0.0240, 0.0255, 0.0092, -0.0018, -0.0024,
        ];
        CompositeFixture {
            quotes,
            active_quotes: vec![2, 7],
            cross_pairs: vec![(2, 7)],
            wide,
        }
    }
}

fn build_composite_stages(quotes: &[f64], wide: bool) -> Vec<MultiCurveStageSpec> {
    let ref_date = Date::from_ymd(2026, 1, 2).expect("valid date");
    let dc = DayCounter::Act365Fixed;
    let mut q_iter = quotes.iter().copied();

    if wide {
        let usd_turn = TurnWindowSpec::new(0.49, 0.50);
        let usd_tmpl =
            CompositeCurveTemplate::new("USD_SOFR", ref_date, dc.clone(), 5.0, vec![2.0])
                .with_meeting_times(vec![0.20])
                .with_turn_windows(vec![usd_turn]);
        let eur_estr_tmpl =
            CompositeCurveTemplate::new("EUR_ESTR", ref_date, dc.clone(), 5.0, vec![]);
        let eur_ibor_tmpl =
            CompositeCurveTemplate::new("EUR_IBOR_6M", ref_date, dc.clone(), 5.0, vec![]);
        let eur_csa_tmpl = CompositeCurveTemplate::new("EUR_USD_CSA", ref_date, dc, 5.0, vec![]);

        let mut usd_insts = vec![
            CompositeInstrumentSpec::Deposit {
                curve_idx: 0,
                start_t: 0.0,
                end_t: 0.10,
                accrual: 0.10,
                quote: q_iter.next().unwrap(),
            },
            CompositeInstrumentSpec::MeetingStepFra {
                curve_idx: 0,
                start_t: 0.20,
                end_t: 0.35,
                accrual: 0.15,
                quote: q_iter.next().unwrap(),
            },
            CompositeInstrumentSpec::TurnForwardSwap {
                curve_idx: 0,
                start_t: usd_turn.start,
                end_t: usd_turn.end,
                accrual: usd_turn.end - usd_turn.start,
                quote: q_iter.next().unwrap(),
            },
        ];
        for &mat in &[1.0, 2.5, 5.0] {
            let (times, accruals) = regular_schedule(mat, 2);
            usd_insts.push(CompositeInstrumentSpec::OisSwap {
                curve_idx: 0,
                payment_times: times,
                accruals,
                quote: q_iter.next().unwrap(),
            });
        }

        let mut eur_insts = Vec::new();
        for &mat in &[1.0, 2.5, 5.0] {
            let (times, accruals) = regular_schedule(mat, 1);
            eur_insts.push(CompositeInstrumentSpec::OisSwap {
                curve_idx: 1,
                payment_times: times,
                accruals,
                quote: q_iter.next().unwrap(),
            });
        }
        for &mat in &[1.0, 2.5, 5.0] {
            let (fix_t, fix_a) = regular_schedule(mat, 1);
            let (flt_t, flt_a) = regular_schedule(mat, 2);
            eur_insts.push(CompositeInstrumentSpec::TenorIborSwap {
                disc_curve_idx: 1,
                proj_curve_idx: 2,
                fixed_times: fix_t,
                fixed_accruals: fix_a,
                float_times: flt_t,
                float_accruals: flt_a,
                quote: q_iter.next().unwrap(),
            });
        }
        eur_insts.push(CompositeInstrumentSpec::FxForwardPoints {
            dom_disc_idx: 0,
            for_disc_idx: 3,
            spot_fx: 1.0850,
            maturity_t: 0.5,
            quote: q_iter.next().unwrap(),
        });
        let (t_2y, a_2y) = regular_schedule(2.0, 2);
        eur_insts.push(CompositeInstrumentSpec::XccyBasisSwap {
            dom_disc_idx: 0,
            dom_proj_idx: 0,
            for_disc_idx: 3,
            for_proj_idx: 1,
            payment_times: t_2y,
            accruals: a_2y,
            is_mtm_resetting: true,
            quote: q_iter.next().unwrap(),
        });
        let (t_5y, a_5y) = regular_schedule(5.0, 2);
        eur_insts.push(CompositeInstrumentSpec::XccyBasisSwap {
            dom_disc_idx: 0,
            dom_proj_idx: 0,
            for_disc_idx: 3,
            for_proj_idx: 1,
            payment_times: t_5y,
            accruals: a_5y,
            is_mtm_resetting: false,
            quote: q_iter.next().unwrap(),
        });
        debug_assert!(q_iter.next().is_none());

        vec![
            MultiCurveStageSpec::new(
                "USD_SOFR_STAGE",
                vec![StageCurveEntry::new(0, usd_tmpl)],
                usd_insts,
            ),
            MultiCurveStageSpec::new(
                "EUR_FX_XCCY_STAGE",
                vec![
                    StageCurveEntry::new(1, eur_estr_tmpl),
                    StageCurveEntry::new(2, eur_ibor_tmpl),
                    StageCurveEntry::new(3, eur_csa_tmpl),
                ],
                eur_insts,
            ),
        ]
    } else {
        let usd_tmpl = CompositeCurveTemplate::new("USD_SOFR", ref_date, dc.clone(), 5.0, vec![]);
        let eur_estr_tmpl =
            CompositeCurveTemplate::new("EUR_ESTR", ref_date, dc.clone(), 5.0, vec![]);
        let eur_csa_tmpl = CompositeCurveTemplate::new("EUR_USD_CSA", ref_date, dc, 5.0, vec![]);

        let mut usd_insts = vec![CompositeInstrumentSpec::Deposit {
            curve_idx: 0,
            start_t: 0.0,
            end_t: 0.25,
            accrual: 0.25,
            quote: q_iter.next().unwrap(),
        }];
        for &mat in &[2.0, 5.0] {
            let (times, accruals) = regular_schedule(mat, 1);
            usd_insts.push(CompositeInstrumentSpec::OisSwap {
                curve_idx: 0,
                payment_times: times,
                accruals,
                quote: q_iter.next().unwrap(),
            });
        }

        let mut estr_insts = Vec::new();
        for &mat in &[1.0, 2.5, 5.0] {
            let (times, accruals) = regular_schedule(mat, 1);
            estr_insts.push(CompositeInstrumentSpec::OisSwap {
                curve_idx: 1,
                payment_times: times,
                accruals,
                quote: q_iter.next().unwrap(),
            });
        }

        let (t_2y, a_2y) = regular_schedule(2.0, 1);
        let (t_5y, a_5y) = regular_schedule(5.0, 1);
        let csa_insts = vec![
            CompositeInstrumentSpec::FxForwardPoints {
                dom_disc_idx: 0,
                for_disc_idx: 2,
                spot_fx: 1.0850,
                maturity_t: 0.5,
                quote: q_iter.next().unwrap(),
            },
            CompositeInstrumentSpec::XccyBasisSwap {
                dom_disc_idx: 0,
                dom_proj_idx: 0,
                for_disc_idx: 2,
                for_proj_idx: 1,
                payment_times: t_2y,
                accruals: a_2y,
                is_mtm_resetting: true,
                quote: q_iter.next().unwrap(),
            },
            CompositeInstrumentSpec::XccyBasisSwap {
                dom_disc_idx: 0,
                dom_proj_idx: 0,
                for_disc_idx: 2,
                for_proj_idx: 1,
                payment_times: t_5y,
                accruals: a_5y,
                is_mtm_resetting: false,
                quote: q_iter.next().unwrap(),
            },
        ];
        debug_assert!(q_iter.next().is_none());

        vec![
            MultiCurveStageSpec::new(
                "USD_SOFR_STAGE",
                vec![StageCurveEntry::new(0, usd_tmpl)],
                usd_insts,
            ),
            MultiCurveStageSpec::new(
                "EUR_ESTR_STAGE",
                vec![StageCurveEntry::new(1, eur_estr_tmpl)],
                estr_insts,
            ),
            MultiCurveStageSpec::new(
                "EUR_XCCY_STAGE",
                vec![StageCurveEntry::new(2, eur_csa_tmpl)],
                csa_insts,
            ),
        ]
    }
}

fn composite_portfolio_pv<T: Real>(curves: &[CompositeDiscountCurve<T>]) -> T {
    let d_usd_2 = curves[0].discount_factor(2.0);
    let d_usd_5 = curves[0].discount_factor(4.5);
    let u_usd_2 = d_usd_2 - T::from_f64(0.928);
    let u_usd_5 = d_usd_5 - T::from_f64(0.843);

    if curves.len() >= 4 {
        let d_estr_3 = curves[1].discount_factor(3.0);
        let d_ibor_2 = curves[2].discount_factor(2.0);
        let d_ibor_4 = curves[2].discount_factor(4.0);
        let d_csa_2 = curves[3].discount_factor(2.0);
        let d_csa_5 = curves[3].discount_factor(4.5);

        let u_estr_3 = d_estr_3 - T::from_f64(0.928);
        let u_ibor = (d_ibor_2 - T::from_f64(0.948)) - (d_ibor_4 - T::from_f64(0.895));
        let u_csa_2 = d_csa_2 - T::from_f64(0.955);
        let u_csa_5 = d_csa_5 - T::from_f64(0.901);

        T::from_f64(0.008) * (u_usd_2 - u_estr_3 + u_ibor + u_csa_2 - u_csa_5)
            + T::from_f64(0.15) * u_usd_5 * u_csa_5
            + T::from_f64(0.12) * u_usd_2 * (u_estr_3 + u_ibor)
            + T::from_f64(0.08) * (u_csa_2 * u_csa_2 + u_usd_2 * u_usd_2 * u_csa_5)
    } else {
        let d_estr_3 = curves[1].discount_factor(3.0);
        let d_csa_2 = curves[2].discount_factor(2.0);
        let d_csa_5 = curves[2].discount_factor(4.5);
        let u_estr_3 = d_estr_3 - T::from_f64(0.928);
        let u_csa_2 = d_csa_2 - T::from_f64(0.955);
        let u_csa_5 = d_csa_5 - T::from_f64(0.901);

        T::from_f64(0.008) * (u_usd_2 - u_estr_3 + u_csa_2 - u_csa_5)
            + T::from_f64(0.15) * u_usd_5 * u_csa_5
            + T::from_f64(0.12) * u_usd_2 * u_estr_3
            + T::from_f64(0.08) * (u_csa_2 * u_csa_2 + u_usd_2 * u_usd_2 * u_csa_5)
    }
}

pub fn benchmark_composite_spline_xccy_ift_gamma(scale: usize) -> ComparisonRow {
    benchmark_composite_spline_xccy_ift_gamma_ordered(scale, false)
}

pub fn benchmark_composite_spline_xccy_ift_gamma_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let fix = composite_fixture(scale >= 5);
    let solver_cfg = GlobalCurveSolverConfig::default();
    let (warmup_iters, samples) = configured_counts(2, 7);
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };

    let baseline = || {
        let q0 = black_box(fix.quotes.as_slice());
        let eval_pv = |qv: &[f64]| -> f64 {
            let stages = build_composite_stages(qv, fix.wide);
            let sys = solve_chained_multicurve_system(&stages, &solver_cfg).unwrap();
            composite_portfolio_pv(&sys.curves)
        };

        let h = 1e-5;
        let p0 = eval_pv(q0);
        let mut q_buf = q0.to_vec();
        let mut diag_gamma = vec![0.0_f64; q0.len()];
        let mut summary = p0;

        for &a in &fix.active_quotes {
            let orig = q_buf[a];
            q_buf[a] = orig + h;
            let p_up = eval_pv(&q_buf);
            q_buf[a] = orig - h;
            let p_dn = eval_pv(&q_buf);
            q_buf[a] = orig;

            let delta_a = (p_up - p_dn) / (2.0 * h);
            let gamma_aa = (p_up - 2.0 * p0 + p_dn) / (h * h);
            diag_gamma[a] = gamma_aa;
            let w_a = 1.0 + 0.03 * (a as f64);
            summary += w_a * delta_a + 0.05 * gamma_aa;
        }

        for &(a, b) in &fix.cross_pairs {
            let (orig_a, orig_b) = (q_buf[a], q_buf[b]);
            q_buf[a] = orig_a + h;
            q_buf[b] = orig_b + h;
            let p_pp = eval_pv(&q_buf);

            q_buf[a] = orig_a - h;
            q_buf[b] = orig_b - h;
            let p_mm = eval_pv(&q_buf);

            q_buf[a] = orig_a;
            q_buf[b] = orig_b;

            let dir_ab = (p_pp - 2.0 * p0 + p_mm) / (h * h);
            let gamma_ab = 0.5 * (dir_ab - diag_gamma[a] - diag_gamma[b]);
            summary += 0.05 * gamma_ab;
        }
        summary
    };

    let sota = || {
        let q0 = black_box(fix.quotes.as_slice());
        let stages = build_composite_stages(q0, fix.wide);
        let sys = solve_chained_multicurve_system(&stages, &solver_cfg).unwrap();
        let p0 = composite_portfolio_pv(&sys.curves);
        let (delta, gamma) = sys
            .portfolio_quote_delta_and_cross_gamma(composite_portfolio_pv)
            .unwrap();

        let mut summary = p0;
        for &a in &fix.active_quotes {
            let w_a = 1.0 + 0.03 * (a as f64);
            summary += w_a * delta[a] + 0.05 * gamma[a][a];
        }
        for &(a, b) in &fix.cross_pairs {
            summary += 0.05 * gamma[a][b];
        }
        summary
    };

    run_comparison_ordered(
        "168_composite_spline_xccy_ift_gamma",
        "Multi-stage log-discount B-spline + FOMC/ECB step + turn XCCY quote Delta & Cross-Gamma: bumped re-solves vs 1-solve Dual2 adjoint IFT",
        cfg,
        1e-4,
        reversed,
        baseline,
        sota,
    )
}

// ============================================================================
// Suite 169: Diamond-Forest Smile, Magic-Strike Fixed Points & ZABR Dupire PDE
// ============================================================================

fn forest_magic_zabr_strikes(wide: bool) -> (Vec<f64>, Vec<f64>, usize, usize) {
    let grid_n = if wide { 41_usize } else { 19_usize };
    let probe = solve_zabr_dupire_smile(
        &ZabrFullParams {
            alpha: 0.15,
            beta: 0.55,
            nu: 0.35,
            rho: -0.35,
            gamma: 1.0,
            shift: 0.10,
        },
        0.40,
        1.0,
        &[0.32, 0.48],
        grid_n,
    )
    .unwrap();
    let dk0 = probe.grid_strikes[1] - probe.grid_strikes[0];

    let zabr_strikes: Vec<f64> = if wide {
        (-12..12)
            .map(|m| 0.40 + ((m as f64) + 0.5) * dk0 * 0.4)
            .collect()
    } else {
        vec![0.40 - 1.5 * dk0, 0.40 + 1.5 * dk0]
    };

    let forest_ks: Vec<f64> = if wide {
        (-6..=6).map(|i| 0.02 * (i as f64)).collect()
    } else {
        vec![-0.06, 0.06]
    };
    let forest_order = if wide { 2 } else { 1 };
    (forest_ks, zabr_strikes, grid_n, forest_order)
}

#[allow(clippy::too_many_arguments)]
fn eval_forest_magic_zabr<T: Real, const P: usize>(
    x: [T; P],
    wide: bool,
    forest_ks: &[f64],
    zabr_strikes: &[f64],
    grid_n: usize,
    forest_order: usize,
    unshared_forest: bool,
    table: &ForestPolynomialTable,
) -> T {
    let c0 = x[0];
    let c1 = x[1 % P];

    // 1. 2F-Bergomi diamond-forest implied volatility strip (tree expectations shared across strikes).
    let b2f = Bergomi2FDiamondModel {
        xi0: T::from_f64(0.04) + c0 * 0.01,
        omega: T::from_f64(0.50) + c1 * 0.05,
        theta: T::from_f64(0.32) + c0 * 0.02,
        k1: T::from_f64(2.50) + c1 * 0.20,
        k2: T::from_f64(0.60),
        rho12: T::from_f64(0.25),
        rho_s1: T::from_f64(-0.65),
        rho_s2: T::from_f64(-0.35),
    };
    let mut acc = T::zero();
    if unshared_forest {
        for &k in forest_ks {
            let iv = evaluate_forest_implied_vol(
                &b2f,
                T::from_f64(0.5),
                &[T::from_f64(k)],
                forest_order,
                table,
            )
            .unwrap()[0];
            acc += iv;
        }
    } else {
        let ks_t: Vec<T> = forest_ks.iter().map(|&k| T::from_f64(k)).collect();
        let forest_ivs =
            evaluate_forest_implied_vol(&b2f, T::from_f64(0.5), &ks_t, forest_order, table)
                .unwrap();
        for iv in forest_ivs {
            acc += iv;
        }
    }

    // 2. Order-5 magic-strike variance and gamma swaps via IFT 1D root lifting.
    let a_svi = T::from_f64(0.022) + c0 * 0.004;
    let b_svi = T::from_f64(0.110) + c1 * 0.015;
    let rho_svi = T::from_f64(-0.45) + c0 * 0.03;
    let sig_svi = T::from_f64(0.18) + c1 * 0.02;
    let smile_fn =
        |k: T| -> T { a_svi + b_svi * (rho_svi * k + (k * k + sig_svi * sig_svi).sqrt()) };
    let atm_guess = 0.042;
    let magic_ord = if wide { 5 } else { 3 };
    let var_swap =
        solve_magic_strike_swap(smile_fn, MagicSwapKind::VarianceSwap, magic_ord, atm_guess)
            .unwrap();
    acc += var_swap * 10.0;

    if wide {
        let gam_swap =
            solve_magic_strike_swap(smile_fn, MagicSwapKind::GammaSwap, 5, atm_guess).unwrap();
        let pow_swap = solve_magic_strike_swap(
            smile_fn,
            MagicSwapKind::PowerSwap(T::from_f64(0.5)),
            5,
            atm_guess,
        )
        .unwrap();
        acc += (gam_swap + pow_swap) * 10.0;
    }

    // 3. Arbitrage-free shifted ZABR exact ODE + implicit Dupire M-matrix Thomas PDE.
    let zabr = ZabrFullParams {
        alpha: T::from_f64(0.15) + c1 * 0.02,
        beta: T::from_f64(0.55) + c0 * 0.04,
        nu: T::from_f64(0.35) + c1 * 0.05,
        rho: T::from_f64(-0.35),
        gamma: T::one(),
        shift: T::from_f64(0.10),
    };
    let fwd = T::from_f64(0.40) + c0 * 0.02;
    let strikes_t: Vec<T> = zabr_strikes.iter().map(|&k| T::from_f64(k)).collect();
    let zabr_res = solve_zabr_dupire_smile(&zabr, fwd, T::one(), &strikes_t, grid_n).unwrap();
    for (&nv, &bv) in zabr_res
        .normal_vols
        .iter()
        .zip(zabr_res.shifted_black_vols.iter())
    {
        acc += nv + bv;
    }
    acc
}

fn run_suite_169<const P: usize>(wide: bool, reversed: bool) -> ComparisonRow {
    let table = ForestPolynomialTable::order_6();
    let (forest_ks, zabr_strikes, grid_n, forest_order) = forest_magic_zabr_strikes(wide);
    let seed = [0.05_f64, -0.04];
    let x0: [f64; P] = std::array::from_fn(|i| seed[i % 2]);
    let h = 4e-4;

    let (warmup_iters, samples) = configured_counts(2, 7);
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };

    let baseline = || {
        let base = black_box(x0);
        let eval_f64 = |q: [f64; P]| -> f64 {
            eval_forest_magic_zabr(
                q,
                wide,
                &forest_ks,
                &zabr_strikes,
                grid_n,
                forest_order,
                wide,
                table,
            )
        };
        let f0 = eval_f64(base);
        let mut total = f0;
        for i in 0..P {
            let mut q_up = base;
            let mut q_dn = base;
            q_up[i] += h;
            q_dn[i] -= h;
            let f_up = eval_f64(q_up);
            let f_dn = eval_f64(q_dn);
            let d1 = (f_up - f_dn) / (2.0 * h);
            let d2 = (f_up - 2.0 * f0 + f_dn) / (h * h);
            total += d1 + 0.05 * d2;
        }
        total
    };

    let sota = || {
        let base = black_box(x0);
        let vars: [Dual2<P>; P] = std::array::from_fn(|i| Dual2::variable(base[i], i));
        let jet = eval_forest_magic_zabr(
            vars,
            wide,
            &forest_ks,
            &zabr_strikes,
            grid_n,
            forest_order,
            false,
            table,
        );
        let mut total = jet.val;
        for i in 0..P {
            total += jet.d1[i] + 0.05 * jet.d2[i][i];
        }
        total
    };

    run_comparison_ordered(
        "169_forest_magic_strike_zabr_pde",
        "Diamond-forest Bergomi2F + order-5 IFT magic-strike swaps + ZABR Dupire Thomas PDE: central FD vs strike-shared Dual2",
        cfg,
        1e-4,
        reversed,
        baseline,
        sota,
    )
}

pub fn benchmark_forest_magic_strike_zabr_pde(scale: usize) -> ComparisonRow {
    benchmark_forest_magic_strike_zabr_pde_ordered(scale, false)
}

pub fn benchmark_forest_magic_strike_zabr_pde_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    if scale >= 5 {
        run_suite_169::<2>(true, reversed)
    } else {
        run_suite_169::<1>(false, reversed)
    }
}

// ============================================================================
// Suite 170: Andersen-Lake Optimal Contour & Certified Forward-Centered COS
// ============================================================================

fn build_bates_from_coords<T: Real, const P: usize>(x: [T; P]) -> (BatesParams<T>, T) {
    let spot = T::from_f64(100.0) + x[0];
    let bates = BatesParams {
        heston: HestonParams {
            v0: T::from_f64(0.045) + x[1 % P] * 0.01,
            kappa: T::from_f64(1.80) + x[2 % P] * 0.20,
            theta: T::from_f64(0.040) + x[3 % P] * 0.01,
            sigma_v: T::from_f64(0.55) + x[1 % P] * 0.04,
            rho: T::from_f64(-0.70),
        },
        lambda: T::from_f64(0.60) + x[2 % P] * 0.05,
        mu_j: T::from_f64(-0.05),
        sigma_j: T::from_f64(0.09),
    };
    (bates, spot)
}

fn run_suite_170<const P: usize>(wide: bool, reversed: bool) -> ComparisonRow {
    let strikes: Vec<f64> = if wide {
        vec![90.0, 97.0, 103.0, 112.0]
    } else {
        vec![102.0]
    };

    let contour_cfg = OptimalContourConfig::default();
    let cos_cfg = CertifiedCosConfig {
        eps_trunc: 1e-9,
        eps_series: 1e-9,
        moment_order: 8,
        smoothness_order_s: 12,
        max_terms: 4096,
    };
    let seed = [0.25_f64, -0.10, 0.15, -0.05];
    let x0: [f64; P] = std::array::from_fn(|i| seed[i % 4]);
    let h = 1e-4;
    let rate = 0.03_f64;
    let div = 0.01_f64;
    let expiry = 0.25_f64;

    let (warmup_iters, samples) = configured_counts(2, 7);
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };

    let baseline = || {
        let base = black_box(x0);
        let eval_unshared = |q: [f64; P]| -> f64 {
            let (bates, spot) = build_bates_from_coords(q);
            let mut sum = 0.0;
            for &k in &strikes {
                let single = [k];
                let c_opt = price_optimal_contour_strip(
                    &bates,
                    spot,
                    &single,
                    rate,
                    div,
                    expiry,
                    true,
                    &contour_cfg,
                )[0];
                let (c_cos, _) = try_certified_cos_price_strip(
                    &bates, spot, &single, rate, div, expiry, true, &cos_cfg,
                )
                .unwrap();
                sum += c_opt + c_cos[0];
            }
            sum
        };

        let mut total = eval_unshared(base);
        for i in 0..P {
            let mut q_up = base;
            let mut q_dn = base;
            q_up[i] += h;
            q_dn[i] -= h;
            total += (eval_unshared(q_up) - eval_unshared(q_dn)) / (2.0 * h);
        }
        total
    };

    let sota = || {
        let base = black_box(x0);
        let vars: [Dual<P>; P] = std::array::from_fn(|i| Dual::variable(base[i], i));
        let (bates_d, spot_d) = build_bates_from_coords(vars);
        let strikes_d: Vec<Dual<P>> = strikes.iter().map(|&k| Dual::from_value(k)).collect();
        let rate_d = Dual::from_value(rate);
        let div_d = Dual::from_value(div);
        let exp_d = Dual::from_value(expiry);

        let c_opt = price_optimal_contour_strip(
            &bates_d,
            spot_d,
            &strikes_d,
            rate_d,
            div_d,
            exp_d,
            true,
            &contour_cfg,
        );
        let (c_cos, _) = try_certified_cos_price_strip(
            &bates_d, spot_d, &strikes_d, rate_d, div_d, exp_d, true, &cos_cfg,
        )
        .unwrap();

        let mut acc = Dual::<P>::zero();
        for (&a, &b) in c_opt.iter().zip(c_cos.iter()) {
            acc += a + b;
        }
        acc.val + acc.d.iter().sum::<f64>()
    };

    run_comparison_ordered(
        "170_optimal_contour_certified_cos",
        "Andersen-Lake optimal angled-contour ExpSinh + Junike-Pankrashkin certified COS strip: per-strike central FD vs strike-shared Dual",
        cfg,
        1e-4,
        reversed,
        baseline,
        sota,
    )
}

pub fn benchmark_optimal_contour_certified_cos(scale: usize) -> ComparisonRow {
    benchmark_optimal_contour_certified_cos_ordered(scale, false)
}

pub fn benchmark_optimal_contour_certified_cos_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    if scale >= 5 {
        run_suite_170::<4>(true, reversed)
    } else {
        run_suite_170::<1>(false, reversed)
    }
}

// ============================================================================
// Suite 171: 10-Parameter 4FPDV Joint SPX/VIX & Multivariate Rough OU Spillover
// ============================================================================

fn eval_pdv_and_mfou<T: Real, const P: usize>(
    x: [T; P],
    spx_strikes: &[(f64, bool)],
    vix_strikes: &[(f64, bool)],
    lags: &[f64],
    wide: bool,
    pdv_cfg: &PdvPricingConfig,
) -> T {
    let pdv_params = FourFactorPdvParams {
        beta0: T::from_f64(0.045) + x[0] * 0.01,
        beta1: T::from_f64(-0.095) + x[1 % P] * 0.02,
        beta2: T::from_f64(0.52) + x[2 % P] * 0.05,
        beta12: T::from_f64(0.16) + x[3 % P] * 0.03,
        lambda10: T::from_f64(42.0) + x[4 % P] * 4.0,
        lambda11: T::from_f64(8.5) + x[5 % P] * 1.0,
        theta1: T::from_f64(0.38) + x[6 % P] * 0.04,
        lambda20: T::from_f64(28.0) + x[7 % P] * 3.0,
        lambda21: T::from_f64(4.0) + x[8 % P] * 0.5,
        theta2: T::from_f64(0.42) + x[9 % P] * 0.04,
    };
    let st0 = FourFactorPdvState {
        r10: T::from_f64(0.015),
        r11: T::from_f64(-0.010),
        r20: T::from_f64(0.038),
        r21: T::from_f64(0.042),
    };
    let spx_opts: Vec<(T, bool)> = spx_strikes
        .iter()
        .map(|&(k, call)| (T::from_f64(k), call))
        .collect();
    let vix_opts: Vec<(T, bool)> = vix_strikes
        .iter()
        .map(|&(k, call)| (T::from_f64(k), call))
        .collect();

    let rep = price_pdv_spx_vix_joint(
        &pdv_params,
        &st0,
        T::from_f64(100.0),
        T::from_f64(0.035),
        T::from_f64(0.012),
        T::from_f64(0.20),
        &spx_opts,
        &vix_opts,
        pdv_cfg,
    );

    let mut total =
        (rep.vix_future + rep.vix_variance_swap_strike + rep.instantaneous_vol_t0) * 10.0;
    for p in rep.spx_prices {
        total += p;
    }
    for p in rep.vix_prices {
        total += p * 10.0;
    }

    let mfou = if wide {
        let e01 = T::from_f64(0.18) + x[8 % P] * 0.02;
        let e02 = T::from_f64(-0.10) + x[9 % P] * 0.02;
        let e12 = T::from_f64(0.14) - x[8 % P] * 0.01;
        MultivariateRoughOuParams {
            hurst: vec![
                T::from_f64(0.10) + x[0] * 0.01,
                T::from_f64(0.15) + x[1 % P] * 0.01,
                T::from_f64(0.22) + x[2 % P] * 0.01,
            ],
            mean_reversion: vec![
                T::from_f64(0.95) + x[3 % P] * 0.10,
                T::from_f64(1.35) + x[4 % P] * 0.10,
                T::from_f64(0.85) + x[5 % P] * 0.10,
            ],
            vol_of_vol: vec![
                T::from_f64(0.45) + x[6 % P] * 0.04,
                T::from_f64(0.38) + x[7 % P] * 0.04,
                T::from_f64(0.52) + x[0] * 0.03,
            ],
            long_run_mean: vec![T::from_f64(-1.6), T::from_f64(-1.8), T::from_f64(-1.4)],
            rho: vec![
                vec![T::one(), T::from_f64(0.65), T::from_f64(0.45)],
                vec![T::from_f64(0.65), T::one(), T::from_f64(0.55)],
                vec![T::from_f64(0.45), T::from_f64(0.55), T::one()],
            ],
            eta: vec![
                vec![T::zero(), e01, e02],
                vec![-e01, T::zero(), e12],
                vec![-e02, -e12, T::zero()],
            ],
        }
    } else {
        let e01 = T::from_f64(0.16) + x[1 % P] * 0.02;
        MultivariateRoughOuParams {
            hurst: vec![
                T::from_f64(0.11) + x[0] * 0.01,
                T::from_f64(0.16) + x[1 % P] * 0.01,
            ],
            mean_reversion: vec![
                T::from_f64(0.90) + x[0] * 0.10,
                T::from_f64(1.30) + x[1 % P] * 0.10,
            ],
            vol_of_vol: vec![
                T::from_f64(0.42) + x[0] * 0.04,
                T::from_f64(0.38) + x[1 % P] * 0.04,
            ],
            long_run_mean: vec![T::from_f64(-1.6), T::from_f64(-1.8)],
            rho: vec![
                vec![T::one(), T::from_f64(0.60)],
                vec![T::from_f64(0.60), T::one()],
            ],
            eta: vec![vec![T::zero(), e01], vec![-e01, T::zero()]],
        }
    };

    let mfou_rep = mfou_cross_covariance_and_spillover(&mfou, lags);
    total += mfou_rep.total_spillover_index * 10.0;
    for mat in &mfou_rep.cross_covariances {
        for row in mat {
            for &val in row {
                total += val;
            }
        }
    }
    total
}

fn run_suite_171<const P: usize>(wide: bool, reversed: bool) -> ComparisonRow {
    let pdv_cfg = if wide {
        PdvPricingConfig {
            n_steps: 12,
            vix_steps: 4,
            n_paths: 128,
            mollifier_delta: 0.03,
            payoff_eps: 1e-2,
            l2_ridge: 1e-3,
            ..PdvPricingConfig::default()
        }
    } else {
        PdvPricingConfig {
            n_steps: 4,
            vix_steps: 2,
            n_paths: 16,
            mollifier_delta: 0.03,
            payoff_eps: 1e-2,
            l2_ridge: 1e-3,
            ..PdvPricingConfig::default()
        }
    };

    let spx_strikes: Vec<(f64, bool)> = if wide {
        vec![(92.0, false), (98.0, false), (100.0, true), (106.0, true)]
    } else {
        vec![(95.0, false), (105.0, true)]
    };
    let vix_strikes: Vec<(f64, bool)> = if wide {
        vec![(0.16, false), (0.19, true), (0.23, true)]
    } else {
        vec![(0.18, true), (0.22, true)]
    };
    let lags: Vec<f64> = if wide {
        vec![-2.0, -0.4, 0.0, 0.4, 2.0]
    } else {
        vec![0.0, 0.3]
    };

    let seed = [
        0.04_f64, -0.03, 0.05, -0.02, 0.06, -0.04, 0.03, -0.05, 0.02, -0.03,
    ];
    let x0: [f64; P] = std::array::from_fn(|i| seed[i % 10]);
    let h = 1e-5;

    let (warmup_iters, samples) = configured_counts(2, 7);
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };

    let baseline = || {
        let base = black_box(x0);
        let eval_f64 = |q: [f64; P]| -> f64 {
            eval_pdv_and_mfou(q, &spx_strikes, &vix_strikes, &lags, wide, &pdv_cfg)
        };
        let mut total = eval_f64(base);
        for i in 0..P {
            let mut q_up = base;
            let mut q_dn = base;
            q_up[i] += h;
            q_dn[i] -= h;
            total += (eval_f64(q_up) - eval_f64(q_dn)) / (2.0 * h);
        }
        total
    };

    let sota = || {
        let base = black_box(x0);
        let vars: [Dual<P>; P] = std::array::from_fn(|i| Dual::variable(base[i], i));
        let out = eval_pdv_and_mfou(vars, &spx_strikes, &vix_strikes, &lags, wide, &pdv_cfg);
        out.val + out.d.iter().sum::<f64>()
    };

    run_comparison_ordered(
        "171_pdv_four_factor_spx_vix_ift",
        "10-parameter 4FPDV joint SPX/VIX non-nested L2 MC + rough OU cross-covariance & Diebold-Yilmaz spillover: central FD vs Dual",
        cfg,
        1e-4,
        reversed,
        baseline,
        sota,
    )
}

pub fn benchmark_pdv_four_factor_spx_vix_ift(scale: usize) -> ComparisonRow {
    benchmark_pdv_four_factor_spx_vix_ift_ordered(scale, false)
}

pub fn benchmark_pdv_four_factor_spx_vix_ift_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    if scale >= 5 {
        run_suite_171::<10>(true, reversed)
    } else {
        run_suite_171::<2>(false, reversed)
    }
}

// ============================================================================
// Suite 172: 2F Cheyette Local Vol, Randomized HW Jamshidian & Affine JCIR++ RFR
// ============================================================================

fn build_rates_ois_curve<T: Real>(shift: T) -> DiscountCurve<T> {
    let ref_date = Date::from_ymd(2025, 1, 2).expect("valid date");
    let pillars = vec![0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 12.0];
    let rates = [
        0.028, 0.029, 0.030, 0.0315, 0.0325, 0.034, 0.035, 0.036, 0.0365,
    ];
    let dfs = pillars
        .iter()
        .zip(rates)
        .map(|(&t, r)| (-(T::from_f64(r) + shift) * t).exp())
        .collect();
    DiscountCurve::new(ref_date, pillars, dfs)
}

fn eval_cheyette_rhw_rfr<T: Real, const P: usize>(
    x: [T; P],
    wide: bool,
    swaption_strikes: &[f64],
    bwd_rfr_strikes: &[f64],
    cheyette_ks: &[f64],
    per_strike_rfr: bool,
) -> T {
    let c0 = x[0];
    let c1 = x[1 % P];
    let curve = build_rates_ois_curve(c0 * 0.01);

    // 1. Randomized Hull-White Jamshidian mixture swaption smile strip (IFT 1D root lifting).
    let n_quad = if wide { 7 } else { 3 };
    let rhw = RandomizedHullWhite::new(
        T::from_f64(0.060) + c0 * 0.01,
        T::from_f64(0.030) + c1 * 0.005,
        vec![
            (1.0, T::from_f64(0.009) + c1 * 0.002),
            (3.0, T::from_f64(0.011) + c0 * 0.002),
        ],
        n_quad,
    );
    let swap_times = if wide {
        vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    } else {
        vec![2.0, 3.0, 4.0]
    };
    let swpt_spec = SwaptionSmileStripSpec {
        notional: T::from_f64(100.0),
        expiry: 2.0,
        swap_times,
        strikes: swaption_strikes.iter().map(|&k| T::from_f64(k)).collect(),
        is_payer: true,
    };
    let swpt_pvs = price_rhw_swaption_strip(&rhw, &curve, &swpt_spec).unwrap();
    let mut total = T::zero();
    for pv in swpt_pvs {
        total += pv;
    }

    // 2. Fontana affine JCIR++ backward-looking RFR caplets (strike-shared ExpSinh Riccati).
    let jcir = CirPlusPlusJumpProcess::new(
        T::from_f64(0.025) + c0 * 0.005,
        T::from_f64(0.006),
        T::from_f64(0.25) + c1 * 0.03,
        T::from_f64(0.065) + c1 * 0.01,
        T::from_f64(0.80) + c0 * 0.10,
        T::from_f64(0.008),
    );
    if per_strike_rfr {
        for &k in bwd_rfr_strikes {
            let pv = price_affine_rfr_caplet_strip(
                &jcir,
                &curve,
                AffineRfrOptionKind::BackwardLookingCaplet,
                0.0,
                0.75,
                1.25,
                &[T::from_f64(k)],
                None,
            )
            .unwrap()[0];
            total += pv * 100.0;
        }
    } else {
        let bwd_k_t: Vec<T> = bwd_rfr_strikes.iter().map(|&k| T::from_f64(k)).collect();
        let bwd_pvs = price_affine_rfr_caplet_strip(
            &jcir,
            &curve,
            AffineRfrOptionKind::BackwardLookingCaplet,
            0.0,
            0.75,
            1.25,
            &bwd_k_t,
            None,
        )
        .unwrap();
        for pv in bwd_pvs {
            total += pv * 100.0;
        }
    }

    // 3. Explicit 2-factor Cheyette 3rd-order local variance across strike grid.
    let cheyette = Cheyette2FLocalVol {
        mu1: T::from_f64(0.04) + c0 * 0.01,
        mu2: T::from_f64(0.26),
        sigma1: T::from_f64(0.011) + c1 * 0.002,
        sigma2: T::from_f64(0.013) + c0 * 0.002,
        rho: T::from_f64(-0.50) + c1 * 0.05,
    };
    let w_var = T::from_f64(4.5e-4) + c1 * 5e-5;
    for &k in cheyette_ks {
        let rep = explicit_cheyette_2f_local_variance(
            &cheyette,
            2.5,
            T::from_f64(k),
            w_var,
            T::from_f64(2.0e-4),
            T::from_f64(-0.020),
            T::from_f64(0.45),
        )
        .unwrap();
        total += (rep.total_local_variance + rep.conditional_y) * 100.0;
    }

    total
}

fn run_suite_172<const P: usize>(wide: bool, reversed: bool) -> ComparisonRow {
    let swaption_strikes: Vec<f64> = if wide {
        vec![0.022, 0.027, 0.032, 0.037, 0.042, 0.047]
    } else {
        vec![0.028, 0.038]
    };
    let bwd_rfr_strikes: Vec<f64> = if wide {
        vec![
            0.014, 0.018, 0.022, 0.026, 0.029, 0.032, 0.035, 0.038, 0.042, 0.046, 0.050, 0.055,
        ]
    } else {
        vec![0.032]
    };
    let cheyette_ks: Vec<f64> = if wide {
        (-6..6).map(|i| 0.0025 * (i as f64)).collect()
    } else {
        vec![-0.01, 0.01]
    };

    let seed = [0.04_f64, -0.03];
    let x0: [f64; P] = std::array::from_fn(|i| seed[i % 2]);
    let h = 2e-4;

    let (warmup_iters, samples) = configured_counts(2, 7);
    let cfg = BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: 1,
    };

    let baseline = || {
        let base = black_box(x0);
        let eval_f64 = |q: [f64; P]| -> f64 {
            eval_cheyette_rhw_rfr(
                q,
                wide,
                &swaption_strikes,
                &bwd_rfr_strikes,
                &cheyette_ks,
                true,
            )
        };
        let f0 = eval_f64(base);
        let mut total = f0;
        for i in 0..P {
            let mut q_up = base;
            let mut q_dn = base;
            q_up[i] += h;
            q_dn[i] -= h;
            let f_up = eval_f64(q_up);
            let f_dn = eval_f64(q_dn);
            let d1 = (f_up - f_dn) / (2.0 * h);
            let d2 = (f_up - 2.0 * f0 + f_dn) / (h * h);
            total += d1 + 0.05 * d2;
        }
        total
    };

    let sota = || {
        let base = black_box(x0);
        let vars: [Dual2<P>; P] = std::array::from_fn(|i| Dual2::variable(base[i], i));
        let jet = eval_cheyette_rhw_rfr(
            vars,
            wide,
            &swaption_strikes,
            &bwd_rfr_strikes,
            &cheyette_ks,
            false,
        );
        let mut total = jet.val;
        for i in 0..P {
            total += jet.d1[i] + 0.05 * jet.d2[i][i];
        }
        total
    };

    run_comparison_ordered(
        "172_cheyette_rhw_affine_rfr",
        "2F Cheyette 3rd-order local vol + rHW Jamshidian IFT smile + Fontana JCIR++ ExpSinh RFR caplets: central FD vs strike-shared Dual2",
        cfg,
        1e-4,
        reversed,
        baseline,
        sota,
    )
}

pub fn benchmark_cheyette_rhw_affine_rfr(scale: usize) -> ComparisonRow {
    benchmark_cheyette_rhw_affine_rfr_ordered(scale, false)
}

pub fn benchmark_cheyette_rhw_affine_rfr_ordered(scale: usize, reversed: bool) -> ComparisonRow {
    if scale >= 5 {
        run_suite_172::<2>(true, reversed)
    } else {
        run_suite_172::<1>(false, reversed)
    }
}
