//! Extended statistical timing and hard numerical-parity benchmark suites covering:
//! 1. Kienitz–Lawson–Swayne shifted-SABR 1D PDE density vs fine-substep implicit FD + Carr–Madan
//! 2. Brigo–Mercurio / Jamshidian CIR++ single-name CDS options & JY ZCIIS/YoY convexity vs CRN MC
//! 3. Vectorized two-stage polynomial ridge Regression DIM + MVA vs nested sub-simulation VaR
//! 4. Commodity APO Turnbull–Wakeman + Schwartz-1F Jamshidian Swaption vs MC / Gauss–Hermite
//! 5. Dated TARF 2D $(S, A)$ Markov bicubic-spline AD Greeks vs CRN central-FD Monte Carlo
//!
//! Registered in [`crate::extended_parity_suite_registry`] separately from the
//! frozen 210-suite [`crate::benchmark_suite_registry`].

use std::hint::black_box;

use crate::harness::{
    BenchConfig, ComparisonRow, def_ordered_forwarders, patch_row_parity, run_comparison_ordered,
    zero_sample_row,
};
use ql_ad::{ArenaTape, Dual, Real, TapeScope, TapeVar};
use ql_commodities::{
    CommodityApoFixing, CommodityApoMcConfig, CommodityApoModel, CommodityApoPayoff,
    CommoditySwaptionPeriod, DatedCommodityApo, DatedCommoditySwaption, Schwartz1FParams,
};
use ql_curves::{FlatForwardCurve, YieldTermStructure, ZeroCurve};
use ql_exotics::{
    DatedTarf, TarfDirection, TarfFixing, TarfGridConfig, TarfMcConfig, TarfPosition,
    TargetRedemptionCapMode,
};
use ql_instruments::{
    DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve, OptionType, SwapType,
};
use ql_math::{PhiloxRng, solve_tridiagonal};
use ql_models::{
    CdsContract, CrCirppComponent, HullWhite1F, InfJyComponent, IrLgm1fParametrization,
};
use ql_time::{Date, DayCounter};
use ql_vol::{
    CarrMadanMarginalProbability, CarrMadanSurface, CarrMadanVolQuoteKind, KlsSabrGridConfig,
    KlsSabrParams, KlsSabrPdeDensity,
};
use ql_xva::{
    DimConfidenceMode, MvaIntegrationRule, NpvCube, RegressionDimCalculator, RegressionDimConfig,
    apply_dim_exposure_reduction, compute_mva_from_dim_profile,
};

fn ymd(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("valid calendar date")
}

// ============================================================================
// Suite 1: KLS Shifted-SABR PDE Density vs Fine-Substep Implicit Reference FD
// ============================================================================

#[derive(Clone, Copy)]
struct KlsSliceSpec {
    params: KlsSabrParams<f64>,
    discount: f64,
}

fn kls_ref_y_of_f(p: &KlsSabrParams<f64>, f: f64) -> f64 {
    let (f0_s, f_s, omb) = (p.forward + p.shift, f + p.shift, 1.0 - p.beta);
    if f_s <= 0.0 {
        -f0_s.powf(omb) / omb
    } else if omb.abs() < 1e-12 {
        (f_s / f0_s).ln()
    } else {
        (f_s.powf(omb) - f0_s.powf(omb)) / omb
    }
}

fn kls_ref_f_of_y(p: &KlsSabrParams<f64>, y: f64) -> f64 {
    let (f0_s, omb) = (p.forward + p.shift, 1.0 - p.beta);
    if omb.abs() < 1e-12 {
        return f0_s * y.exp() - p.shift;
    }
    let arg = f0_s.powf(omb) + omb * y;
    if arg <= 0.0 {
        -p.shift
    } else {
        arg.powf(1.0 / omb) - p.shift
    }
}

fn kls_ref_z_of_y(p: &KlsSabrParams<f64>, y: f64) -> f64 {
    if p.nu <= 1e-12 {
        return y / p.alpha;
    }
    let zeta = p.nu * y / p.alpha;
    let disc = (1.0 + 2.0 * p.rho * zeta + zeta * zeta).sqrt();
    ((disc + zeta + p.rho) / (1.0 + p.rho)).ln() / p.nu
}

fn kls_ref_y_of_z(p: &KlsSabrParams<f64>, z: f64) -> f64 {
    if p.nu <= 1e-12 {
        return p.alpha * z;
    }
    let w = p.nu * z;
    (p.alpha / p.nu) * (w.sinh() + p.rho * (w.cosh() - 1.0))
}

fn kls_ref_gamma(p: &KlsSabrParams<f64>, f: f64) -> f64 {
    let f0_s = p.forward + p.shift;
    if (f - p.forward).abs() <= 1e-12 * f0_s.max(1.0) {
        p.beta * f0_s.powf(p.beta - 1.0)
    } else {
        ((f + p.shift).powf(p.beta) - f0_s.powf(p.beta)) / (f - p.forward)
    }
}

/// Independent fine-substep fully-implicit backward-Euler solver for the conservative
/// KLS effective-forward Fokker–Planck PDE with absorbing boundaries `(P_L, P_R)`.
fn solve_kls_fine_implicit_fd(
    params: &KlsSabrParams<f64>,
    z_steps: usize,
    n_time_steps: usize,
    n_std_dev: f64,
    strikes: &[f64],
    discount: f64,
) -> (Vec<f64>, f64, f64) {
    let m = z_steps - 2;
    let f0_s = params.forward + params.shift;
    let z_sym = params.expiry.sqrt() * n_std_dev;
    let f_floor = if params.beta <= 0.95 {
        -params.shift
    } else {
        f0_s * (-25.0_f64).exp() - params.shift
    };
    let z_floor = kls_ref_z_of_y(params, kls_ref_y_of_f(params, f_floor));
    let lower_clamped = z_floor > -z_sym;
    let z_min = if lower_clamped { z_floor } else { -z_sym };
    let z_cap = kls_ref_z_of_y(
        params,
        kls_ref_y_of_f(params, f0_s * 25.0_f64.exp() - params.shift),
    );
    let z_max_init = z_cap.min(z_sym);
    let h0 = (z_max_init - z_min) / (m as f64);

    let (k0, h, z_max) = if -z_min >= 0.5 * h0 {
        let mut k0 = ((-z_min / h0) - 0.5).round().clamp(0.0, (m - 1) as f64) as usize;
        if z_min + (m as f64) * (-z_min / (k0 as f64 + 0.5)) > z_cap {
            k0 = ((-z_min / h0) - 0.5).ceil().clamp(0.0, (m - 1) as f64) as usize;
        }
        let h = -z_min / (k0 as f64 + 0.5);
        (k0, h, z_min + h * (m as f64))
    } else {
        (0usize, z_max_init / (m as f64 - 0.5), z_max_init)
    };

    let f_min = if params.beta <= 0.95 && lower_clamped {
        -params.shift
    } else {
        kls_ref_f_of_y(params, kls_ref_y_of_z(params, z_min))
    };
    let f_max = kls_ref_f_of_y(params, kls_ref_y_of_z(params, z_max));

    let (mut y_int, mut f_int) = (Vec::with_capacity(m), Vec::with_capacity(m));
    for k in 0..m {
        if k == k0 {
            y_int.push(0.0);
            f_int.push(params.forward);
        } else {
            let zk = if k0 == 0 && -z_min < 0.5 * h0 {
                h * (k as f64)
            } else {
                z_min + h * (k as f64 + 0.5)
            };
            let yk = kls_ref_y_of_z(params, zk);
            y_int.push(yk);
            f_int.push(kls_ref_f_of_y(params, yk));
        }
    }

    let mut delta = Vec::with_capacity(m + 1);
    delta.push(2.0 * (f_int[0] - f_min));
    delta.extend(f_int.windows(2).map(|w| w[1] - w[0]));
    delta.push(2.0 * (f_max - f_int[m - 1]));

    let dt = params.expiry / (n_time_steps as f64);
    let mut base_a = Vec::with_capacity(m);
    let mut drift_step = Vec::with_capacity(m);
    for k in 0..m {
        let yk = y_int[k];
        let vol_sq = params.alpha * params.alpha
            + 2.0 * params.rho * params.alpha * params.nu * yk
            + params.nu * params.nu * yk * yk;
        base_a.push(
            vol_sq * (f_int[k] + params.shift).powf(2.0 * params.beta)
                / (0.5 * (delta[k] + delta[k + 1])),
        );
        let rate = (params.rho
            * params.nu
            * params.alpha
            * kls_ref_gamma(params, f_int[k])
            * params.expiry)
            .clamp(-50.0, 50.0)
            / params.expiry;
        drift_step.push((rate * dt).exp());
    }

    let (mut em, mut q, mut q_next, mut scratch) = (
        vec![1.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
        vec![0.0_f64; m],
    );
    q[k0] = 1.0;
    let (mut p_left, mut p_right) = (0.0_f64, 0.0_f64);
    let (mut lower, mut diag, mut upper) =
        (vec![0.0_f64; m - 1], vec![1.0_f64; m], vec![0.0_f64; m - 1]);

    for _ in 0..n_time_steps {
        for k in 0..m {
            em[k] *= drift_step[k];
        }
        for k in 0..m {
            let ak = base_a[k] * em[k];
            let inv_dl = if k == 0 {
                1.0 / delta[0]
            } else {
                0.5 / delta[k]
            };
            let inv_dr = if k == m - 1 {
                1.0 / delta[m]
            } else {
                0.5 / delta[k + 1]
            };
            diag[k] = 1.0 + dt * ak * (inv_dl + inv_dr);
            if k > 0 {
                lower[k - 1] = -dt * (base_a[k - 1] * em[k - 1]) * (0.5 / delta[k]);
            }
            if k + 1 < m {
                upper[k] = -dt * (base_a[k + 1] * em[k + 1]) * (0.5 / delta[k + 1]);
            }
        }
        solve_tridiagonal(&lower, &diag, &upper, &q, &mut q_next, &mut scratch);
        p_left += dt * (base_a[0] * em[0] / delta[0]) * q_next[0];
        p_right += dt * (base_a[m - 1] * em[m - 1] / delta[m]) * q_next[m - 1];
        std::mem::swap(&mut q, &mut q_next);
    }

    let total_prob = p_left + p_right + q.iter().sum::<f64>();
    let num_fwd = f_min * p_left
        + f_max * p_right
        + f_int.iter().zip(&q).map(|(&fj, &qj)| fj * qj).sum::<f64>();

    let mut edges = Vec::with_capacity(m + 1);
    edges.push(f_min);
    edges.extend(f_int.windows(2).map(|w| 0.5 * (w[0] + w[1])));
    edges.push(f_max);

    let calls = strikes
        .iter()
        .map(|&strike| {
            let undisc = if strike <= f_min {
                num_fwd - strike * total_prob
            } else if strike >= f_max {
                0.0
            } else {
                let k = edges
                    .partition_point(|&e| e <= strike)
                    .saturating_sub(1)
                    .min(m - 1);
                let (a, b, fk, qk) = (edges[k], edges[k + 1], f_int[k], q[k]);
                let h_cell = b - a;
                let mu = (fk - a) / h_cell;
                let partial = if (1.0 / 3.0..=2.0 / 3.0).contains(&mu) {
                    let alpha = 6.0 * mu - 3.0;
                    let (p0, p1) = (1.0 - alpha, 1.0 + alpha);
                    let (u, v) = ((strike - a) / h_cell, (b - strike) / h_cell);
                    qk * h_cell * v * v * ((p0 * v + p1 * u) / 6.0 + p1 / 3.0)
                } else {
                    let (ql, qr) = ((1.0 - mu) * qk, mu * qk);
                    if strike <= fk {
                        let rl = fk - strike;
                        ql * rl * rl / (2.0 * (fk - a)) + qr * (0.5 * (fk + b) - strike)
                    } else {
                        let rr = b - strike;
                        qr * rr * rr / (2.0 * (b - fk))
                    }
                };
                partial
                    + (f_max - strike) * p_right
                    + f_int[(k + 1)..]
                        .iter()
                        .zip(&q[(k + 1)..])
                        .map(|(&fj, &qj)| (fj - strike) * qj)
                        .sum::<f64>()
            };
            discount * undisc
        })
        .collect();

    (calls, total_prob, num_fwd)
}

fn check_kls_carr_madan(
    slices: &[KlsSliceSpec],
    strikes: &[f64],
    calls: &[Vec<f64>],
    cal_expiries: &[f64],
    f0: f64,
    vol_kind: CarrMadanVolQuoteKind,
) -> (bool, bool) {
    let n_cal = cal_expiries.len();
    let mut all_marginal = true;
    let mut cal_undisc = Vec::with_capacity(n_cal);
    for (idx, (s, row)) in slices.iter().zip(calls).enumerate() {
        let undisc: Vec<f64> = row.iter().map(|&c| c / s.discount).collect();
        let cm = CarrMadanMarginalProbability::from_call_prices(
            strikes.to_vec(),
            s.params.forward,
            s.params.expiry,
            undisc.clone(),
            vol_kind,
        )
        .expect("Carr-Madan slice");
        all_marginal &= cm.arbitrage_free();
        if idx < n_cal {
            cal_undisc.push(undisc);
        }
    }
    let surf = CarrMadanSurface::from_call_prices(
        cal_expiries.to_vec(),
        vec![f0; n_cal],
        strikes.to_vec(),
        cal_undisc,
        vol_kind,
    )
    .expect("Carr-Madan surface");
    (
        all_marginal,
        surf.surface_arbitrage_free() && !surf.has_calendar_arbitrage(),
    )
}

#[derive(Default, Clone)]
struct KlsBenchTrace {
    calls: Vec<Vec<f64>>,
    puts: Vec<Vec<f64>>,
    total_probs: Vec<f64>,
    num_fwds: Vec<f64>,
    all_marginal_arb_free: bool,
    calendar_surface_arb_free: bool,
}

impl KlsBenchTrace {
    fn summary(&self) -> f64 {
        let (mut acc, mut n) = (0.0, 0usize);
        for (s_idx, row) in self.calls.iter().enumerate() {
            let ws = 1.0 + 0.07 * (s_idx as f64);
            for (k_idx, &c) in row.iter().enumerate() {
                acc += ws * (1.0 + 0.03 * (k_idx as f64)) * c;
                n += 1;
            }
        }
        acc / (n.max(1) as f64)
    }
}

pub fn benchmark_kls_sabr_pde_density_vs_fine_fd_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r12_01_kls_sabr_pde_density_vs_fine_fd";
    let desc = "KlsSabrPdeDensity two-stage Lawson-Swayne tridiagonal strip valuation across multi-strike smile slices vs fine-substep implicit reference PDE + Carr-Madan zero-arbitrage";
    let tol = 1e-4;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let (shift, f0) = (0.025, 0.015);
    let cal_expiries: Vec<f64> = if wide {
        vec![1.0, 2.0, 4.0]
    } else {
        vec![1.0, 2.0]
    };
    let mut slices: Vec<KlsSliceSpec> = cal_expiries
        .iter()
        .map(|&expiry| KlsSliceSpec {
            params: KlsSabrParams {
                forward: f0,
                expiry,
                alpha: 0.055,
                beta: 0.5,
                rho: -0.35,
                nu: 0.45,
                shift,
            },
            discount: (-0.03 * expiry).exp(),
        })
        .collect();
    slices.push(KlsSliceSpec {
        params: KlsSabrParams {
            forward: f0,
            expiry: 5.0,
            alpha: 0.050,
            beta: 0.2,
            rho: -0.70,
            nu: 1.05,
            shift,
        },
        discount: (-0.03 * 5.0_f64).exp(),
    });
    let strikes = vec![
        -0.018, -0.010, -0.005, 0.000, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.045, 0.060,
        0.080,
    ];
    let vol_kind = CarrMadanVolQuoteKind::shifted_lognormal(shift);
    let (ref_z, ref_t) = if wide { (202, 720) } else { (162, 420) };
    let sota_cfg = KlsSabrGridConfig {
        z_steps: if wide { 122 } else { 102 },
        t_steps: if wide { 30 } else { 24 },
        n_std_dev: 5.5,
    };

    let mut base = KlsBenchTrace::default();
    let mut sota = KlsBenchTrace::default();
    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let (sl, ks) = (black_box(slices.as_slice()), black_box(strikes.as_slice()));
            let mut trace = KlsBenchTrace::default();
            for s in sl {
                let (calls, tot_p, nfwd) =
                    solve_kls_fine_implicit_fd(&s.params, ref_z, ref_t, 5.5, ks, s.discount);
                trace.calls.push(calls);
                trace.total_probs.push(tot_p);
                trace.num_fwds.push(nfwd);
            }
            (trace.all_marginal_arb_free, trace.calendar_surface_arb_free) =
                check_kls_carr_madan(sl, ks, &trace.calls, &cal_expiries, f0, vol_kind);
            let summary = trace.summary();
            base = trace;
            summary
        },
        || {
            let (sl, ks) = (black_box(slices.as_slice()), black_box(strikes.as_slice()));
            let mut trace = KlsBenchTrace::default();
            for s in sl {
                let pde = KlsSabrPdeDensity::try_new(s.params, sota_cfg).expect("KLS PDE density");
                trace
                    .calls
                    .push(ks.iter().map(|&k| pde.call_price(k, s.discount)).collect());
                trace
                    .puts
                    .push(ks.iter().map(|&k| pde.put_price(k, s.discount)).collect());
                trace.total_probs.push(pde.total_probability());
                trace.num_fwds.push(pde.numerical_forward());
            }
            (trace.all_marginal_arb_free, trace.calendar_surface_arb_free) =
                check_kls_carr_madan(sl, ks, &trace.calls, &cal_expiries, f0, vol_kind);
            let summary = trace.summary();
            sota = trace;
            summary
        },
    );

    assert!(
        sota.all_marginal_arb_free && base.all_marginal_arb_free,
        "Carr-Madan marginal arbitrage detected on KLS slices"
    );
    assert!(
        sota.calendar_surface_arb_free && base.calendar_surface_arb_free,
        "Carr-Madan calendar arbitrage detected on KLS surface"
    );

    let mut max_diff = 0.0_f64;
    for (s_idx, spec) in slices.iter().enumerate() {
        let p_err = (sota.total_probs[s_idx] - 1.0).abs();
        let f_err = (sota.num_fwds[s_idx] - spec.params.forward).abs();
        assert!(p_err < 1e-12 && (base.total_probs[s_idx] - 1.0).abs() < 1e-12);
        assert!(
            f_err < 1e-10,
            "KLS slice {s_idx} martingale err={f_err:.3e}"
        );
        max_diff = max_diff.max(p_err).max(f_err);
        for (k_idx, &k) in strikes.iter().enumerate() {
            let pcp = (sota.calls[s_idx][k_idx]
                - sota.puts[s_idx][k_idx]
                - spec.discount * (spec.params.forward - k))
                .abs();
            assert!(pcp < 1e-12, "KLS slice {s_idx} k={k} PCP err={pcp:.3e}");
            let d = (sota.calls[s_idx][k_idx] - base.calls[s_idx][k_idx]).abs();
            assert!(d < tol, "KLS vs fine FD call diff={d:.3e} >= {tol:.3e}");
            max_diff = max_diff.max(d);
        }
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 2: CIR++ Jamshidian CDS Option + JY ZCIIS/YoY Convexity vs Pathwise MC
// ============================================================================

struct CirppJyFixture {
    dc: FlatForwardCurve<f64>,
    cir: CrCirppComponent<f64>,
    nom: ZeroCurve<f64>,
    real: ZeroCurve<f64>,
    jy: InfJyComponent<f64>,
}

impl CirppJyFixture {
    fn new() -> Self {
        let dc = FlatForwardCurve::new(Date(0), 0.035);
        let pillar_times = vec![0.5, 1.0, 2.0, 3.0, 5.0, 7.0];
        let hazards = [0.016, 0.020, 0.024, 0.027, 0.031, 0.034];
        let mut surv = Vec::with_capacity(pillar_times.len());
        let (mut prev_t, mut cum_h) = (0.0_f64, 0.0_f64);
        for (&t, &h) in pillar_times.iter().zip(&hazards) {
            cum_h += h * (t - prev_t);
            surv.push((-cum_h).exp());
            prev_t = t;
        }
        let cir =
            CrCirppComponent::try_new(0.45, 0.024, 0.14, 0.020, pillar_times, surv).expect("CIR++");
        let nom = ZeroCurve::new(
            Date(0),
            vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
            vec![0.032, 0.034, 0.036, 0.038, 0.041, 0.043],
        );
        let real = ZeroCurve::new(
            Date(0),
            vec![0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
            vec![0.011, 0.012, 0.013, 0.014, 0.015, 0.016],
        );
        let nom_ir = IrLgm1fParametrization::from_hull_white_piecewise(
            vec![1.0, 3.0],
            vec![0.04, 0.03, 0.025],
            vec![0.009, 0.011, 0.010],
        )
        .expect("nom LGM");
        let real_ir = IrLgm1fParametrization::from_hull_white_piecewise(
            vec![0.5, 2.5],
            vec![0.05, 0.035, 0.03],
            vec![0.006, 0.0075, 0.007],
        )
        .expect("real LGM");
        let jy = InfJyComponent::try_new(
            nom_ir,
            real_ir,
            100.0,
            vec![1.5, 4.0],
            vec![0.019, 0.025, 0.022],
            0.45,
            0.30,
            -0.25,
        )
        .expect("JY model");
        Self {
            dc,
            cir,
            nom,
            real,
            jy,
        }
    }
}

#[derive(Default, Clone)]
struct CirppJyTrace {
    cds_payer_ko: Vec<f64>,
    cds_receiver_ko: Vec<f64>,
    cds_atm_payer_nko: f64,
    jy_yoy_fwd_ratio: f64,
    jy_yoy_cap: f64,
    jy_yoy_floor: f64,
    jy_zc_cap: f64,
    jy_zc_floor: f64,
}

impl CirppJyTrace {
    fn summary(&self) -> f64 {
        let mut acc = self.cds_atm_payer_nko
            + 0.25 * self.jy_yoy_fwd_ratio
            + self.jy_yoy_cap
            + self.jy_yoy_floor
            + self.jy_zc_cap
            + self.jy_zc_floor;
        for (i, (&p, &r)) in self
            .cds_payer_ko
            .iter()
            .zip(&self.cds_receiver_ko)
            .enumerate()
        {
            acc += (1.0 + 0.05 * (i as f64)) * (p + r);
        }
        acc / ((6 + 2 * self.cds_payer_ko.len()).max(1) as f64)
    }
}

pub fn benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r12_02_cirpp_jamshidian_cds_option_vs_pathwise_mc";
    let desc = "CrCirppComponent exact Brigo-Mercurio Jamshidian CDS options + InfJyComponent ZCIIS/YoY analytic convexity vs pathwise Andersen-QE & JY CRN antithetic Monte Carlo";
    let tol = 6e-4;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let fx = CirppJyFixture::new();
    let payment_times: Vec<f64> = (1..=16).map(|i| 1.0 + 0.25 * (i as f64)).collect();
    let accruals = vec![0.25_f64; 16];
    let base_cds = CdsContract {
        start_time: 1.0,
        payment_times: &payment_times,
        accruals: &accruals,
        spread: 0.02,
        recovery_rate: 0.40,
        notional: 1.0,
    };
    let fair_spread = fx
        .cir
        .cds_fair_spread(&fx.dc, &base_cds, 0.0, fx.cir.y0())
        .expect("fair CDS spread");
    let strikes: Vec<f64> = [0.85, 1.00, 1.15]
        .iter()
        .map(|&m| fair_spread * m)
        .collect();
    let (s_yoy, t_yoy, k_yoy, k_zc) = (2.0, 3.0, 0.022, 0.023);
    let (cir_pairs, cir_steps, jy_pairs) = if wide {
        (10_000usize, 24usize, 24_000usize)
    } else {
        (5_000usize, 20usize, 14_000usize)
    };

    let mut mc = CirppJyTrace::default();
    let mut an = CirppJyTrace::default();
    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let f = black_box(&fx);
            let rng_c = PhiloxRng::new(0x2026_1202);
            let dt = base_cds.start_time / (cir_steps as f64);
            let df_e = f.dc.discount_factor(base_cds.start_time);
            let lgd = 1.0 - base_cds.recovery_rate;
            let (mut pay_ko, mut rec_ko, mut atm_nko) =
                (vec![0.0; strikes.len()], vec![0.0; strikes.len()], 0.0);

            for p in 0..cir_pairs {
                let (mut yp, mut ilp, mut yn, mut iln, mut t) =
                    (f.cir.y0(), 0.0, f.cir.y0(), 0.0, 0.0);
                let mut z4 = [0.0; 4];
                for s in 0..cir_steps {
                    if s % 4 == 0 {
                        z4 = rng_c.normal4(p as u64, (s / 4) as u32);
                    }
                    let z = z4[s % 4];
                    let (yp_n, dlp) = f.cir.step(t, t + dt, yp, z).expect("QE +");
                    let (yn_n, dln) = f.cir.step(t, t + dt, yn, -z).expect("QE -");
                    (yp, ilp, yn, iln, t) = (yp_n, ilp + dlp, yn_n, iln + dln, t + dt);
                }
                let (sp, sn) = ((-ilp).exp(), (-iln).exp());
                let (dp, dn) = (df_e * sp, df_e * sn);
                let vp = f
                    .cir
                    .cds_valuation(&f.dc, &base_cds, base_cds.start_time, yp, true)
                    .expect("cond CDS +");
                let vn = f
                    .cir
                    .cds_valuation(&f.dc, &base_cds, base_cds.start_time, yn, true)
                    .expect("cond CDS -");
                for (j, &k) in strikes.iter().enumerate() {
                    let np = vp.protection_leg_pv - base_cds.notional * k * vp.risky_pv01;
                    let nn = vn.protection_leg_pv - base_cds.notional * k * vn.risky_pv01;
                    pay_ko[j] += 0.5 * (dp * np.max(0.0) + dn * nn.max(0.0));
                    rec_ko[j] += 0.5 * (dp * (-np).max(0.0) + dn * (-nn).max(0.0));
                    if j == 1 {
                        let fp = df_e * (1.0 - sp) * base_cds.notional * lgd;
                        let fn_ = df_e * (1.0 - sn) * base_cds.notional * lgd;
                        atm_nko += 0.5 * (dp * np.max(0.0) + fp + dn * nn.max(0.0) + fn_);
                    }
                }
            }
            let inv_cp = 1.0 / (cir_pairs as f64);
            pay_ko.iter_mut().for_each(|v| *v *= inv_cp);
            rec_ko.iter_mut().for_each(|v| *v *= inv_cp);
            atm_nko *= inv_cp;

            let st1 =
                f.jy.step_kernel(&f.nom, &f.real, 0.0, s_yoy)
                    .expect("JY st1");
            let st2 =
                f.jy.step_kernel(&f.nom, &f.real, s_yoy, t_yoy)
                    .expect("JY st2");
            let rng_j = PhiloxRng::new(0x2026_1203);
            let (zc_k, yoy_k) = ((1.0 + k_zc).powf(t_yoy), 1.0 + k_yoy);
            let (mut s_fwd, mut s_yc, mut s_yf, mut s_zc, mut s_zf) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for p in 0..jy_pairs {
                let (n0, n1) = (rng_j.normal4(p as u64, 0), rng_j.normal4(p as u64, 1));
                let (z1, z2) = ([n0[0], n0[1], n0[2]], [n0[3], n1[0], n1[1]]);
                let s1p = st1.advance([0.0; 3], z1);
                let s2p = st2.advance(s1p, z2);
                let s1n = st1.advance([0.0; 3], [-z1[0], -z1[1], -z1[2]]);
                let s2n = st2.advance(s1n, [-z2[0], -z2[1], -z2[2]]);
                let inv_np = 1.0 / f.jy.nominal_ir().numeraire(&f.nom, t_yoy, s2p[0]);
                let inv_nn = 1.0 / f.jy.nominal_ir().numeraire(&f.nom, t_yoy, s2n[0]);
                let (yp_r, yn_r) = ((s2p[2] - s1p[2]).exp(), (s2n[2] - s1n[2]).exp());
                let (zp_r, zn_r) = (s2p[2].exp(), s2n[2].exp());
                s_fwd += 0.5 * (yp_r * inv_np + yn_r * inv_nn);
                s_yc += 0.5 * ((yp_r - yoy_k).max(0.0) * inv_np + (yn_r - yoy_k).max(0.0) * inv_nn);
                s_yf += 0.5 * ((yoy_k - yp_r).max(0.0) * inv_np + (yoy_k - yn_r).max(0.0) * inv_nn);
                s_zc += 0.5 * ((zp_r - zc_k).max(0.0) * inv_np + (zn_r - zc_k).max(0.0) * inv_nn);
                s_zf += 0.5 * ((zc_k - zp_r).max(0.0) * inv_np + (zc_k - zn_r).max(0.0) * inv_nn);
            }
            let inv_jp = 1.0 / (jy_pairs as f64);
            let trace = CirppJyTrace {
                cds_payer_ko: pay_ko,
                cds_receiver_ko: rec_ko,
                cds_atm_payer_nko: atm_nko,
                jy_yoy_fwd_ratio: (s_fwd * inv_jp) / f.nom.discount_factor(t_yoy),
                jy_yoy_cap: s_yc * inv_jp,
                jy_yoy_floor: s_yf * inv_jp,
                jy_zc_cap: s_zc * inv_jp,
                jy_zc_floor: s_zf * inv_jp,
            };
            let summary = trace.summary();
            mc = trace;
            summary
        },
        || {
            let f = black_box(&fx);
            let mut pay_ko = Vec::with_capacity(strikes.len());
            let mut rec_ko = Vec::with_capacity(strikes.len());
            for &k in &strikes {
                let cds = CdsContract {
                    spread: k,
                    ..base_cds
                };
                pay_ko.push(
                    f.cir
                        .cds_option_price(&f.dc, &cds, true, true)
                        .expect("pay KO"),
                );
                rec_ko.push(
                    f.cir
                        .cds_option_price(&f.dc, &cds, false, true)
                        .expect("rec KO"),
                );
            }
            let atm_cds = CdsContract {
                spread: strikes[1],
                ..base_cds
            };
            let trace = CirppJyTrace {
                cds_payer_ko: pay_ko,
                cds_receiver_ko: rec_ko,
                cds_atm_payer_nko: f
                    .cir
                    .cds_option_price(&f.dc, &atm_cds, true, false)
                    .expect("ATM NKO"),
                jy_yoy_fwd_ratio: f
                    .jy
                    .yoy_forward_ratio(&f.nom, &f.real, 0.0, s_yoy, t_yoy, [0.0, 0.0])
                    .expect("YoY fwd"),
                jy_yoy_cap: f
                    .jy
                    .yoy_option_price(&f.nom, &f.real, s_yoy, t_yoy, 1.0, k_yoy, 1.0, true)
                    .expect("YoY cap"),
                jy_yoy_floor: f
                    .jy
                    .yoy_option_price(&f.nom, &f.real, s_yoy, t_yoy, 1.0, k_yoy, 1.0, false)
                    .expect("YoY flr"),
                jy_zc_cap: f
                    .jy
                    .zciis_option_price(&f.nom, &f.real, t_yoy, k_zc, 1.0, true)
                    .expect("ZC cap"),
                jy_zc_floor: f
                    .jy
                    .zciis_option_price(&f.nom, &f.real, t_yoy, k_zc, 1.0, false)
                    .expect("ZC flr"),
            };
            let summary = trace.summary();
            an = trace;
            summary
        },
    );

    for (j, &k) in strikes.iter().enumerate() {
        let cds = CdsContract {
            spread: k,
            ..base_cds
        };
        let fwd_npv = fx
            .cir
            .cds_valuation(&fx.dc, &cds, 0.0, fx.cir.y0(), true)
            .expect("fwd")
            .npv;
        assert!((an.cds_payer_ko[j] - an.cds_receiver_ko[j] - fwd_npv).abs() < 1e-12);
    }
    let fep = base_cds.notional
        * (1.0 - base_cds.recovery_rate)
        * fx.dc.discount_factor(base_cds.start_time)
        * (1.0
            - fx.cir
                .market_survival_probability(base_cds.start_time)
                .expect("Q"));
    assert!((an.cds_atm_payer_nko - an.cds_payer_ko[1] - fep).abs() < 1e-12);
    let yoy_swap = fx
        .jy
        .yoy_swaplet_npv(
            &fx.nom, &fx.real, 0.0, s_yoy, t_yoy, 1.0, k_yoy, 1.0, true, [0.0; 2],
        )
        .expect("YoY swap");
    let zc_swap = fx
        .jy
        .zciis_npv(&fx.nom, &fx.real, 0.0, t_yoy, k_zc, 1.0, true, [0.0; 3])
        .expect("ZC swap");
    assert!((an.jy_yoy_cap - an.jy_yoy_floor - yoy_swap).abs() < 1e-12);
    assert!((an.jy_zc_cap - an.jy_zc_floor - zc_swap).abs() < 1e-12);
    assert!(
        fx.jy
            .yoy_convexity_exponent(0.0, s_yoy, t_yoy)
            .expect("conv")
            .abs()
            > 1e-6
    );

    let mut max_diff = 0.0_f64;
    for (lbl, a, b) in [
        (
            "cds_atm_payer_nko",
            an.cds_atm_payer_nko,
            mc.cds_atm_payer_nko,
        ),
        ("jy_yoy_fwd_ratio", an.jy_yoy_fwd_ratio, mc.jy_yoy_fwd_ratio),
        ("jy_yoy_cap", an.jy_yoy_cap, mc.jy_yoy_cap),
        ("jy_yoy_floor", an.jy_yoy_floor, mc.jy_yoy_floor),
        ("jy_zc_cap", an.jy_zc_cap, mc.jy_zc_cap),
        ("jy_zc_floor", an.jy_zc_floor, mc.jy_zc_floor),
    ] {
        let d = (a - b).abs();
        assert!(d < tol, "Suite 2 {lbl} diff={d:.3e} >= {tol:.3e}");
        max_diff = max_diff.max(d);
    }
    for j in 0..strikes.len() {
        let (dp, dr) = (
            (an.cds_payer_ko[j] - mc.cds_payer_ko[j]).abs(),
            (an.cds_receiver_ko[j] - mc.cds_receiver_ko[j]).abs(),
        );
        assert!(
            dp < tol && dr < tol,
            "Suite 2 CDS[{j}] dp={dp:.3e} dr={dr:.3e}"
        );
        max_diff = max_diff.max(dp).max(dr);
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 3: Regression DIM + MVA vs Per-Path Nested Empirical Sub-Simulation VaR
// ============================================================================

// Model years, annual coupons, paid and reset before each integer observation.
// A 10/252 closeout never crosses another payment on the half-year grid.
struct DimSwapMark {
    alpha: f64,
    bonds: Vec<(f64, f64)>,
}

impl DimSwapMark {
    fn new(hw: &HullWhite1F<f64>, curve: &FlatForwardCurve<f64>, t: f64, pays: &[f64]) -> Self {
        let alpha = curve.instantaneous_forward(t) + 0.5 * (hw.sigma * hw.b_factor(0., t)).powi(2);
        let bonds = pays
            .iter()
            .copied()
            .filter(|&p| p > t)
            .map(|p| hw.zcb_affine_coeffs(curve, t, p))
            .collect();
        Self { alpha, bonds }
    }

    fn bond(&self, x: f64, (a, b): (f64, f64)) -> f64 {
        a * (-b * (self.alpha + x)).exp()
    }

    fn gross_fixing(&self, x: f64) -> f64 {
        1.0 / self.bond(x, self.bonds[0])
    }

    // The known coupon plus the floating leg from the next reset telescope
    // to (1 + L_fixed) P(t, next) − P(t, final). Both marks keep that fixing.
    fn price(&self, x: f64, gross: f64, notional: f64, fixed_rate: f64) -> f64 {
        let mut dfs = self.bonds.iter().map(|&pair| self.bond(x, pair));
        let first = dfs.next().expect("pending annual coupon");
        let (mut value, mut last) = ((gross - fixed_rate) * first, first);
        for df in dfs {
            value -= fixed_rate * df;
            last = df;
        }
        notional * (value - last)
    }
}

struct DimNettingFixture {
    times: Vec<f64>,
    mpor: f64,
    hw: HullWhite1F<f64>,
    r_flat: f64,
    swap_notional: f64,
    fixed_rate: f64,
    pay_times: Vec<f64>,
    fx1_notional: f64,
    fx2_notional: f64,
    fx_vol: f64,
    chol3: [[f64; 3]; 3],
    dfs: Vec<f64>,
    im_spreads: Vec<f64>,
    surv: Vec<f64>,
    gross_fixings: Vec<Vec<f64>>,
    default_cube: NpvCube<f64>,
    delta_npv: Vec<Vec<f64>>,
    regressors: Vec<Vec<Vec<f64>>>,
}

impl DimNettingFixture {
    fn new(wide: bool) -> Self {
        let times = if wide {
            vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
        } else {
            vec![0.5, 1.0, 1.5, 2.0]
        };
        let (n_paths, mpor, r_flat) = (if wide { 4_096 } else { 2_560 }, 10.0 / 252.0, 0.03);
        let hw = HullWhite1F {
            a: 0.05,
            sigma: 0.012,
        };
        let curve = FlatForwardCurve::new(ymd(2026, 1, 2), r_flat);
        let (swap_notional, fixed_rate, pay_times) = (10.0, 0.03045, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let (fx1_notional, fx2_notional, s0, fx_vol) = (4.0, -4.0, 1.10, 0.11);
        let (r01, r02, r12) = (0.35_f64, -0.25_f64, 0.40_f64);
        let l11 = (1.0 - r01 * r01).sqrt();
        let l21 = (r12 - r01 * r02) / l11;
        let l22 = (1.0 - r02 * r02 - l21 * l21).sqrt();
        let chol3 = [[1.0, 0.0, 0.0], [r01, l11, 0.0], [r02, l21, l22]];

        let dfs: Vec<f64> = times.iter().map(|&t| (-r_flat * t).exp()).collect();
        let im_spreads = vec![0.0085; times.len()];
        let surv: Vec<f64> = times.iter().map(|&t| (-0.018 * t).exp()).collect();
        let swap_at = |t| DimSwapMark::new(&hw, &curve, t, &pay_times);
        let initial_gross = swap_at(0.).gross_fixing(0.);
        let steps: Vec<_> = times
            .iter()
            .map(|&t| (swap_at(t), swap_at(t + mpor)))
            .collect();

        let e_mpor = (-hw.a * mpor).exp();
        let std_x_mpor = hw.sigma * ((1.0 - (-2.0 * hw.a * mpor).exp()) / (2.0 * hw.a)).sqrt();
        let (std_fx_mpor, drift_fx_mpor) = (fx_vol * mpor.sqrt(), -0.5 * fx_vol * fx_vol * mpor);
        let rng = PhiloxRng::new(0x2026_1204);

        let nt = times.len();
        let mut gross_fixings = vec![vec![0.; n_paths]; nt];
        let mut default_cube = NpvCube::<f64>::try_new(1, times.clone(), n_paths).expect("cube");
        let mut delta_npv = vec![vec![0.0; n_paths]; nt];
        let mut regressors = vec![vec![vec![0.0; 3]; n_paths]; nt];

        for p in 0..n_paths {
            let mut gross = initial_gross;
            let (mut x, mut ls1, mut ls2, mut prev_t) = (0.0, s0.ln(), s0.ln(), 0.0);
            for (k, &t_k) in times.iter().enumerate() {
                let dt = t_k - prev_t;
                let n4 = rng.normal4(p as u64, (2 * k) as u32);
                let z0 = n4[0];
                let z1 = chol3[1][0] * z0 + chol3[1][1] * n4[1];
                let z2 = chol3[2][0] * z0 + chol3[2][1] * n4[1] + chol3[2][2] * n4[2];
                x = (-hw.a * dt).exp() * x
                    + hw.sigma * ((1.0 - (-2.0 * hw.a * dt).exp()) / (2.0 * hw.a)).sqrt() * z0;
                let (d_dt, s_dt) = (-0.5 * fx_vol * fx_vol * dt, fx_vol * dt.sqrt());
                ls1 += d_dt + s_dt * z1;
                ls2 += d_dt + s_dt * z2;
                let (s1_t, s2_t) = (ls1.exp(), ls2.exp());

                let m4 = rng.normal4(p as u64, (2 * k + 1) as u32);
                let zm0 = m4[0];
                let zm1 = chol3[1][0] * zm0 + chol3[1][1] * m4[1];
                let zm2 = chol3[2][0] * zm0 + chol3[2][1] * m4[1] + chol3[2][2] * m4[2];
                let dx = (e_mpor - 1.0) * x + std_x_mpor * zm0;
                let s1_m = s1_t * (drift_fx_mpor + std_fx_mpor * zm1).exp();
                let s2_m = s2_t * (drift_fx_mpor + std_fx_mpor * zm2).exp();

                let (at_default, at_closeout) = &steps[k];
                if t_k.fract() == 0. {
                    gross = at_default.gross_fixing(x);
                }
                gross_fixings[k][p] = gross;
                let v_s0 = at_default.price(x, gross, swap_notional, fixed_rate);
                let v_s1 = at_closeout.price(x + dx, gross, swap_notional, fixed_rate);
                default_cube.set(
                    0,
                    k,
                    p,
                    v_s0 + fx1_notional * (s1_t - s0) + fx2_notional * (s2_t - s0),
                );
                delta_npv[k][p] =
                    (v_s1 - v_s0) + fx1_notional * (s1_m - s1_t) + fx2_notional * (s2_m - s2_t);
                regressors[k][p] = vec![x, s1_t, s2_t];
                prev_t = t_k;
            }
        }

        Self {
            times,
            mpor,
            hw,
            r_flat,
            swap_notional,
            fixed_rate,
            pay_times,
            fx1_notional,
            fx2_notional,
            fx_vol,
            chol3,
            dfs,
            im_spreads,
            surv,
            gross_fixings,
            default_cube,
            delta_npv,
            regressors,
        }
    }
}

#[derive(Default, Clone)]
struct DimMvaTrace {
    expected_dim: Vec<f64>,
    mva: f64,
    dim_reduced_epe: Vec<f64>,
}

impl DimMvaTrace {
    fn summary(&self) -> f64 {
        let mut acc = 10.0 * self.mva;
        for (k, &d) in self.expected_dim.iter().enumerate() {
            acc += (1.0 + 0.08 * (k as f64)) * d;
        }
        acc / ((self.expected_dim.len() + 1).max(1) as f64)
    }
}

/// Empirical quantile via Blom's normal-order-statistic plotting position `(k - 3/8) / (m + 1/4)`.
fn blom_empirical_quantile(buf: &mut [f64], alpha: f64) -> f64 {
    let m = buf.len();
    let pos = (alpha * (m as f64 + 0.25) - 0.625).clamp(0.0, (m - 1) as f64);
    let (lo, hi) = (pos.floor() as usize, (pos.floor() as usize + 1).min(m - 1));
    let w = pos - (lo as f64);
    let (_, q_lo, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
    let v_lo = *q_lo;
    if hi == lo || right.is_empty() {
        return v_lo;
    }
    let v_hi = right.iter().copied().fold(f64::INFINITY, f64::min);
    v_lo + w * (v_hi - v_lo)
}

pub fn benchmark_regression_dim_and_mva_vs_nested_var_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r12_03_regression_dim_and_mva_vs_nested_var";
    let desc = "RegressionDimCalculator vectorized two-stage polynomial ridge conditional variance + MVA vs per-path nested empirical sub-simulation VaR across netting-set grids";
    let tol = 1.5e-2;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let fx = DimNettingFixture::new(wide);
    let (confidence, m_inner) = (0.99_f64, if wide { 640usize } else { 512usize });
    let (n_paths, nt) = (fx.default_cube.n_paths, fx.times.len());
    let mut last_nested = DimMvaTrace::default();
    let mut reg = DimMvaTrace::default();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let f = black_box(&fx);
            let curve = FlatForwardCurve::new(ymd(2026, 1, 2), f.r_flat);
            let e_mpor = (-f.hw.a * f.mpor).exp();
            let std_x =
                f.hw.sigma * ((1.0 - (-2.0 * f.hw.a * f.mpor).exp()) / (2.0 * f.hw.a)).sqrt();
            let (std_fx, drift_fx) = (
                f.fx_vol * f.mpor.sqrt(),
                -0.5 * f.fx_vol * f.fx_vol * f.mpor,
            );
            let (rng, half_m) = (PhiloxRng::new(0x2026_1205), m_inner / 2);

            let mut nested_cube =
                NpvCube::<f64>::try_new(1, f.times.clone(), n_paths).expect("nested cube");
            let mut expected_dim = Vec::with_capacity(nt);
            let mut inner_buf = vec![0.0_f64; m_inner];

            for (k, &t_k) in f.times.iter().enumerate() {
                let at_default = DimSwapMark::new(&f.hw, &curve, t_k, &f.pay_times);
                let at_closeout = DimSwapMark::new(&f.hw, &curve, t_k + f.mpor, &f.pay_times);
                let mut dim_sum = 0.0_f64;
                for p in 0..n_paths {
                    let &[x0, s1_0, s2_0] = f.regressors[k][p].as_slice() else {
                        unreachable!("three state variables")
                    };
                    let gross = f.gross_fixings[k][p];
                    let v0 = at_default.price(x0, gross, f.swap_notional, f.fixed_rate);
                    let revalue =
                        |x| at_closeout.price(x, gross, f.swap_notional, f.fixed_rate) - v0;
                    let r_base = e_mpor * x0;
                    let mut mean_dv = 0.0_f64;
                    let path_key = ((k as u64) << 20) | (p as u64);

                    for pair in 0..half_m {
                        let n4 = rng.normal4(path_key, pair as u32);
                        let z0 = n4[0];
                        let z1 = f.chol3[1][0] * z0 + f.chol3[1][1] * n4[1];
                        let z2 = f.chol3[2][0] * z0 + f.chol3[2][1] * n4[1] + f.chol3[2][2] * n4[2];
                        let dp = revalue(r_base + std_x * z0)
                            + f.fx1_notional * s1_0 * ((drift_fx + std_fx * z1).exp() - 1.0)
                            + f.fx2_notional * s2_0 * ((drift_fx + std_fx * z2).exp() - 1.0);
                        let dn = revalue(r_base - std_x * z0)
                            + f.fx1_notional * s1_0 * ((drift_fx - std_fx * z1).exp() - 1.0)
                            + f.fx2_notional * s2_0 * ((drift_fx - std_fx * z2).exp() - 1.0);
                        (inner_buf[2 * pair], inner_buf[2 * pair + 1]) = (dp, dn);
                        mean_dv += dp + dn;
                    }
                    mean_dv /= m_inner as f64;
                    inner_buf.iter_mut().for_each(|v| *v -= mean_dv);
                    let dim_p = blom_empirical_quantile(&mut inner_buf, confidence).max(0.0);
                    nested_cube.set(0, k, p, dim_p);
                    dim_sum += dim_p;
                }
                expected_dim.push(dim_sum / (n_paths as f64));
            }
            let adj = apply_dim_exposure_reduction(&f.default_cube, 0, &nested_cube, false)
                .expect("nested DIM reduction");
            let mva = compute_mva_from_dim_profile(
                &f.times,
                &expected_dim,
                &f.dfs,
                &f.im_spreads,
                Some(&f.surv),
                MvaIntegrationRule::Trapezoidal,
            )
            .expect("nested MVA");
            let trace = DimMvaTrace {
                expected_dim,
                mva,
                dim_reduced_epe: adj.expected_positive_exposure,
            };
            let summary = trace.summary();
            last_nested = trace;
            summary
        },
        || {
            let f = black_box(&fx);
            let calc = RegressionDimCalculator::new(RegressionDimConfig::<f64> {
                confidence,
                confidence_mode: DimConfidenceMode::NormalParametric,
                max_poly_order: 2,
                ridge_lambda: 1e-6,
                ..Default::default()
            })
            .expect("RegressionDimCalculator");
            let rep = calc
                .compute(&f.times, &f.delta_npv, Some(&f.regressors))
                .expect("Regression DIM");
            let adj = apply_dim_exposure_reduction(&f.default_cube, 0, &rep.dim_cube, false)
                .expect("regression DIM reduction");
            let mva = compute_mva_from_dim_profile(
                &f.times,
                &rep.expected_dim,
                &f.dfs,
                &f.im_spreads,
                Some(&f.surv),
                MvaIntegrationRule::Trapezoidal,
            )
            .expect("regression MVA");
            let trace = DimMvaTrace {
                expected_dim: rep.expected_dim,
                mva,
                dim_reduced_epe: adj.expected_positive_exposure,
            };
            let summary = trace.summary();
            reg = trace;
            summary
        },
    );

    // Independent flat-curve control. With zero volatility each coupon has
    // the same known floating rate, even midway through the coupon year.
    let flat = FlatForwardCurve::new(ymd(2026, 1, 2), fx.r_flat);
    let deterministic = HullWhite1F { sigma: 0., ..fx.hw };
    let gross = DimSwapMark::new(&deterministic, &flat, 0., &fx.pay_times).gross_fixing(0.);
    assert!((gross - fx.r_flat.exp()).abs() < 1e-14);
    for t in [0.5, 0.5 + fx.mpor, 1.0, 1.0 + fx.mpor] {
        let mark = DimSwapMark::new(&deterministic, &flat, t, &fx.pay_times);
        let par = mark.price(0., gross, fx.swap_notional, fx.r_flat.exp_m1());
        assert!(par.abs() < 1e-12, "annual par swap at {t} valued at {par}");
    }
    let nested = last_nested;
    let mut max_diff = (reg.mva - nested.mva).abs();
    assert!(
        reg.mva > 0.0 && max_diff / nested.mva.max(1e-12) < 0.035,
        "Suite 3 MVA mismatch: reg={:.6e} nested={:.6e}",
        reg.mva,
        nested.mva
    );
    for k in 0..nt {
        if fx.times[k].fract() != 0. {
            if k == 0 {
                assert!(
                    fx.gross_fixings[k]
                        .iter()
                        .all(|g| (g - gross).abs() < 1e-14)
                );
            } else {
                assert_eq!(fx.gross_fixings[k], fx.gross_fixings[k - 1]);
            }
        }
        let raw_epe: f64 = fx
            .default_cube
            .time_slice(0, k)
            .iter()
            .map(|&v| v.max(0.0))
            .sum::<f64>()
            / (n_paths as f64);
        assert!(reg.dim_reduced_epe[k] < raw_epe);
        assert!(nested.dim_reduced_epe[k] < raw_epe);
        let epe_diff = (reg.dim_reduced_epe[k] - nested.dim_reduced_epe[k]).abs();
        assert!(
            epe_diff < tol,
            "Suite 3 reduced EPE[{k}] diff={epe_diff:.3e}"
        );
        max_diff = max_diff.max(epe_diff);
        let d_dim = (reg.expected_dim[k] - nested.expected_dim[k]).abs();
        let rel = d_dim / nested.expected_dim[k].max(1e-12);
        assert!(
            d_dim < tol && rel < 0.035,
            "Suite 3 expected_dim[{k}] diff={d_dim:.3e} rel={rel:.4}"
        );
        max_diff = max_diff.max(d_dim);
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 4: Commodity APO Turnbull–Wakeman + Jamshidian Swaption Parity
// ============================================================================

struct CommodityFixture {
    as_of: Date,
    dc: DayCounter,
    disc: FlatForwardCurve<f64>,
    s1f: Schwartz1FParams<f64>,
    apos: Vec<DatedCommodityApo<f64>>,
    swaptions: Vec<DatedCommoditySwaption<f64>>,
}

impl CommodityFixture {
    fn new(wide: bool) -> Self {
        let as_of = ymd(2025, 1, 2);
        let dc = DayCounter::Act365Fixed;
        let disc = FlatForwardCurve::with_day_counter(as_of, 0.042, dc.clone());
        let s1f = Schwartz1FParams::new(0.85, 0.28).expect("Schwartz1F");

        let mut fresh_fix: Vec<CommodityApoFixing<f64>> = [
            (ymd(2025, 3, 15), ymd(2025, 4, 15), 1.0, 3.48),
            (ymd(2025, 5, 15), ymd(2025, 6, 15), 2.0, 3.55),
            (ymd(2025, 7, 15), ymd(2025, 8, 15), 2.0, 3.62),
            (ymd(2025, 9, 15), ymd(2025, 10, 15), 3.0, 3.68),
            (ymd(2025, 11, 15), ymd(2025, 12, 15), 1.0, 3.76),
            (ymd(2026, 1, 15), ymd(2026, 2, 1), 1.0, 3.82),
        ]
        .iter()
        .map(|&(fd, md, w, fwd)| CommodityApoFixing::future(fd, md, w, fwd, None))
        .collect();
        CommodityApoFixing::normalize_weights(&mut fresh_fix).expect("weights");

        let seas_fix: Vec<CommodityApoFixing<f64>> = [
            (ymd(2024, 11, 15), ymd(2024, 12, 15), 0.15, 3.35, Some(3.40)),
            (ymd(2024, 12, 20), ymd(2025, 1, 20), 0.15, 3.42, Some(3.52)),
            (ymd(2025, 3, 15), ymd(2025, 4, 15), 0.15, 3.50, None),
            (ymd(2025, 5, 15), ymd(2025, 6, 15), 0.20, 3.58, None),
            (ymd(2025, 7, 15), ymd(2025, 8, 15), 0.20, 3.66, None),
            (ymd(2025, 9, 15), ymd(2025, 10, 15), 0.15, 3.74, None),
        ]
        .iter()
        .map(|&(fd, md, w, fwd, r)| {
            let f = CommodityApoFixing::future(fd, md, w, fwd, None);
            r.map_or(f, |rx| f.with_realized(rx))
        })
        .collect();

        let mk_apo = |fix: &[CommodityApoFixing<f64>], g, s, k, opt, pay| {
            DatedCommodityApo::new(
                fix.to_vec(),
                g,
                s,
                k,
                1.0,
                opt,
                pay,
                CommodityApoPayoff::default(),
                None,
            )
            .expect("APO")
        };
        let mut apos = vec![
            mk_apo(
                &fresh_fix,
                1.0,
                0.0,
                3.62,
                OptionType::Call,
                ymd(2026, 2, 10),
            ),
            mk_apo(
                &fresh_fix,
                1.0,
                0.0,
                3.62,
                OptionType::Put,
                ymd(2026, 2, 10),
            ),
            mk_apo(
                &seas_fix,
                1.1,
                -0.15,
                3.80,
                OptionType::Call,
                ymd(2025, 10, 25),
            ),
            mk_apo(
                &seas_fix,
                1.1,
                -0.15,
                3.80,
                OptionType::Put,
                ymd(2025, 10, 25),
            ),
        ];
        if wide {
            apos.push(mk_apo(
                &fresh_fix,
                1.0,
                0.0,
                3.90,
                OptionType::Call,
                ymd(2026, 2, 10),
            ));
            apos.push(mk_apo(
                &fresh_fix,
                1.0,
                0.0,
                3.40,
                OptionType::Put,
                ymd(2026, 2, 10),
            ));
        }

        let expiry = ymd(2025, 9, 15);
        let mk_sw = |ty: SwapType, shift_k: f64| {
            let mut raw = vec![
                (0.10, ymd(2025, 10, 15), ymd(2025, 10, 25), 3.60, 3.58),
                (0.15, ymd(2025, 12, 15), ymd(2025, 12, 24), 3.72, 3.68),
                (0.12, ymd(2026, 2, 15), ymd(2026, 2, 25), 3.80, 3.75),
                (0.18, ymd(2026, 4, 15), ymd(2026, 4, 24), 3.74, 3.78),
                (0.13, ymd(2026, 6, 15), ymd(2026, 6, 25), 3.66, 3.70),
                (0.12, ymd(2026, 8, 15), ymd(2026, 8, 25), 3.62, 3.65),
            ];
            if wide {
                raw.push((0.14, ymd(2026, 10, 15), ymd(2026, 10, 25), 3.68, 3.66));
                raw.push((0.16, ymd(2026, 12, 15), ymd(2026, 12, 24), 3.75, 3.72));
            }
            let periods = raw
                .into_iter()
                .map(|(n, mat, pay, fwd, fix)| CommoditySwaptionPeriod {
                    notional: n,
                    futures_maturity: mat,
                    payment_date: pay,
                    forward_price: fwd,
                    fixed_price: fix + shift_k,
                })
                .collect();
            DatedCommoditySwaption::new(expiry, ty, periods).expect("Swaption")
        };
        let mut swaptions = vec![
            mk_sw(SwapType::Payer, 0.0),
            mk_sw(SwapType::Receiver, 0.0),
            mk_sw(SwapType::Payer, 0.35),
            mk_sw(SwapType::Receiver, -0.35),
        ];
        if wide {
            swaptions.push(mk_sw(SwapType::Payer, -0.25));
            swaptions.push(mk_sw(SwapType::Receiver, 0.25));
        }

        Self {
            as_of,
            dc,
            disc,
            s1f,
            apos,
            swaptions,
        }
    }
}

#[derive(Default, Clone)]
struct CommodityParityTrace {
    apo_npvs: Vec<f64>,
    swaption_npvs: Vec<f64>,
    swaption_swap_pvs: Vec<f64>,
    swaption_crit_check: Vec<f64>,
}

impl CommodityParityTrace {
    fn summary(&self) -> f64 {
        let mut acc = 0.0;
        for (i, &v) in self.apo_npvs.iter().enumerate() {
            acc += (1.0 + 0.04 * (i as f64)) * v;
        }
        for (i, &v) in self.swaption_npvs.iter().enumerate() {
            acc += (1.0 + 0.06 * (i as f64)) * v;
        }
        acc / ((self.apo_npvs.len() + self.swaption_npvs.len()).max(1) as f64)
    }
}

pub fn benchmark_commodity_apo_and_jamshidian_swaption_parity_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r12_04_commodity_apo_and_jamshidian_swaption_parity";
    let desc = "DatedCommodityApo Turnbull-Wakeman + DatedCommoditySwaption Jamshidian decomposition vs Schwartz-1F CRN Monte Carlo and Gauss-Hermite state integration";
    let tol = 3.0e-3;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let fx = CommodityFixture::new(wide);
    let apo_model = CommodityApoModel::Schwartz1F(fx.s1f);
    let mc_cfg = CommodityApoMcConfig {
        paths: if wide { 49_152 } else { 32_768 },
        seed: 0x2026_1206,
        antithetic: true,
    };
    let gh_order = if wide { 128 } else { 96 };
    let mut base = CommodityParityTrace::default();
    let mut sota = CommodityParityTrace::default();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let f = black_box(&fx);
            let trace = CommodityParityTrace {
                apo_npvs: f
                    .apos
                    .iter()
                    .map(|a| {
                        a.price_monte_carlo(f.as_of, &f.dc, &f.disc, &apo_model, mc_cfg)
                            .expect("APO MC")
                            .npv
                    })
                    .collect(),
                swaption_npvs: f
                    .swaptions
                    .iter()
                    .map(|s| {
                        s.price_gauss_hermite(f.as_of, &f.dc, &f.disc, &f.s1f, gh_order)
                            .expect("Swaption GH")
                    })
                    .collect(),
                ..Default::default()
            };
            let summary = trace.summary();
            base = trace;
            summary
        },
        || {
            let f = black_box(&fx);
            let apo_npvs = f
                .apos
                .iter()
                .map(|a| {
                    a.price_turnbull_wakeman(f.as_of, &f.dc, &f.disc, &apo_model)
                        .expect("APO TW")
                        .npv
                })
                .collect();
            let (mut sw_npvs, mut sw_pvs, mut sw_crit) = (
                Vec::with_capacity(f.swaptions.len()),
                Vec::with_capacity(f.swaptions.len()),
                Vec::with_capacity(f.swaptions.len()),
            );
            for s in &f.swaptions {
                let v = s
                    .price_jamshidian(f.as_of, &f.dc, &f.disc, &f.s1f)
                    .expect("Swaption Jamshidian");
                let cs: f64 = v
                    .components
                    .iter()
                    .map(|c| c.weight * c.critical_strike)
                    .sum();
                sw_npvs.push(v.npv);
                sw_pvs.push(v.swap_pv);
                sw_crit.push((cs - v.fixed_leg_pv).abs());
            }
            let trace = CommodityParityTrace {
                apo_npvs,
                swaption_npvs: sw_npvs,
                swaption_swap_pvs: sw_pvs,
                swaption_crit_check: sw_crit,
            };
            let summary = trace.summary();
            sota = trace;
            summary
        },
    );

    let mut max_diff = 0.0_f64;
    for (c_i, p_i) in [(0usize, 1usize), (2usize, 3usize)] {
        let vc = fx.apos[c_i]
            .price_turnbull_wakeman(fx.as_of, &fx.dc, &fx.disc, &apo_model)
            .expect("call");
        let rhs = fx.apos[c_i].quantity
            * vc.discount_factor
            * (fx.apos[c_i].gearing * vc.expected_average + fx.apos[c_i].spread
                - fx.apos[c_i].strike);
        assert!((sota.apo_npvs[c_i] - sota.apo_npvs[p_i] - rhs).abs() < 1e-11);
    }
    for (i, (&tw, &mc)) in sota.apo_npvs.iter().zip(&base.apo_npvs).enumerate() {
        let d = (tw - mc).abs();
        assert!(
            d < tol,
            "Suite 4 APO[{i}] TW vs MC diff={d:.3e} >= {tol:.3e}"
        );
        max_diff = max_diff.max(d);
    }
    assert!(
        (sota.swaption_npvs[0] - sota.swaption_npvs[1] - sota.swaption_swap_pvs[0]).abs() < 1e-11
    );
    for (i, (&j_npv, &gh_npv)) in sota
        .swaption_npvs
        .iter()
        .zip(&base.swaption_npvs)
        .enumerate()
    {
        let d = (j_npv - gh_npv).abs();
        assert!(
            d < 1e-11 * j_npv.abs().max(1.0) && sota.swaption_crit_check[i] < 1e-11,
            "Suite 4 Swaption[{i}] Jamshidian vs GH diff={d:.3e}"
        );
        max_diff = max_diff.max(d);
    }

    patch_row_parity(&mut row, max_diff);
    row
}

// ============================================================================
// Suite 5: Dated TARF 2D (S, A) Markov Grid AD Greeks vs CRN FD Monte Carlo
// ============================================================================

fn build_tarf_market<T: Real>(
    as_of: Date,
    d_max: Date,
    rate: T,
    carry: T,
    vol: T,
) -> DatedEquityMarket<T> {
    let dc = DayCounter::Act365Fixed;
    let t = dc.year_fraction(as_of, d_max, None, None);
    DatedEquityMarket {
        risk_free: EquityDiscountCurve::from_log_discounts(
            as_of,
            dc.clone(),
            vec![(d_max, -rate * t)],
        )
        .expect("rf curve"),
        carry: EquityDiscountCurve::from_log_discounts(
            as_of,
            dc.clone(),
            vec![(d_max, -carry * t)],
        )
        .expect("carry curve"),
        variance: EquityVarianceCurve::new(as_of, dc, vec![(d_max, vol * vol * t)])
            .expect("var curve"),
    }
}

fn build_tarf_contract<T: Real>(
    schedule: &[(Date, Date)],
    strike: T,
    target_cap: T,
) -> DatedTarf<T> {
    let fixings = schedule
        .iter()
        .map(|&(fd, sd)| TarfFixing::new(fd, sd, strike, T::one(), T::one(), T::from_f64(2.0)))
        .collect();
    DatedTarf::new(
        TarfDirection::Buy,
        TarfPosition::Long,
        fixings,
        target_cap,
        TargetRedemptionCapMode::ExactCap,
    )
    .expect("DatedTarf")
}

#[derive(Default, Clone)]
struct TarfGreeksTrace {
    price: f64,
    delta: f64,
    vega: f64,
    rho: f64,
    cap_delta: f64,
    tape_ops: usize,
}

impl TarfGreeksTrace {
    fn summary(&self) -> f64 {
        self.price + 0.1 * self.delta + 0.1 * self.vega + 0.05 * self.rho + 0.1 * self.cap_delta
    }
}

pub fn benchmark_tarf_2d_markov_grid_aad_vs_fd_mc_ordered(
    scale: usize,
    reversed: bool,
) -> ComparisonRow {
    let id = "r12_05_tarf_2d_markov_grid_aad_vs_fd_mc";
    let desc = "DatedTarf 2D (S, A) Markov bicubic-spline grid AD Greeks (Dual & ArenaTape AAD) vs central-FD bump-and-revalue CRN Monte Carlo";
    let tol = 3.5e-2;
    let cfg = BenchConfig::one_per_sample(1, 5);
    if cfg.samples == 0 {
        return zero_sample_row(id, desc, tol);
    }

    let wide = scale >= 5;
    let (as_of, d_max) = (ymd(2025, 4, 1), ymd(2025, 4, 1).add_days(420));
    let (n_fix, step_days) = if wide { (6i32, 60) } else { (4i32, 90) };
    let schedule: Vec<(Date, Date)> = (1..=n_fix)
        .map(|k| {
            (
                as_of.add_days(step_days * k),
                as_of.add_days(step_days * k + 2),
            )
        })
        .collect();

    let (spot0, strike0, cap0, r0, q0, vol0) = (1.10_f64, 1.07_f64, 0.16_f64, 0.045, 0.020, 0.14);
    let grid_cfg = TarfGridConfig {
        num_spot_nodes: if wide { 56 } else { 48 },
        num_accrual_nodes: if wide { 25 } else { 21 },
        quad_points: if wide { 16 } else { 14 },
        num_std_devs: 8.0,
    };
    let mc_cfg = TarfMcConfig {
        num_paths: if wide { 120_000 } else { 80_000 },
        seed: 0x2026_1207,
        antithetic: true,
        target_smoothing_eps: 0.0,
        barrier_smoothing_eps: 0.0,
    };
    let (h_s, h_v, h_r, h_c) = (0.015, 0.005, 0.0025, 0.005);
    let mut mc = TarfGreeksTrace::default();
    let mut ad = TarfGreeksTrace::default();

    let mut row = run_comparison_ordered(
        id,
        desc,
        cfg,
        tol,
        reversed,
        || {
            let sched = black_box(schedule.as_slice());
            let eval_mc = |s: f64, v: f64, r: f64, cap: f64| -> f64 {
                let mkt = build_tarf_market(as_of, d_max, r, q0, v);
                build_tarf_contract(sched, strike0, cap)
                    .price_mc(as_of, s, &[], &mkt, &mc_cfg)
                    .expect("TARF MC")
                    .price
            };
            let trace = TarfGreeksTrace {
                price: eval_mc(spot0, vol0, r0, cap0),
                delta: (eval_mc(spot0 + h_s, vol0, r0, cap0)
                    - eval_mc(spot0 - h_s, vol0, r0, cap0))
                    / (2.0 * h_s),
                vega: (eval_mc(spot0, vol0 + h_v, r0, cap0) - eval_mc(spot0, vol0 - h_v, r0, cap0))
                    / (2.0 * h_v),
                rho: (eval_mc(spot0, vol0, r0 + h_r, cap0) - eval_mc(spot0, vol0, r0 - h_r, cap0))
                    / (2.0 * h_r),
                cap_delta: (eval_mc(spot0, vol0, r0, cap0 + h_c)
                    - eval_mc(spot0, vol0, r0, cap0 - h_c))
                    / (2.0 * h_c),
                tape_ops: 0,
            };
            let summary = trace.summary();
            mc = trace;
            summary
        },
        || {
            let sched = black_box(schedule.as_slice());
            let (s_d, v_d, r_d, c_d) = (
                Dual::<4>::variable(spot0, 0),
                Dual::<4>::variable(vol0, 1),
                Dual::<4>::variable(r0, 2),
                Dual::<4>::variable(cap0, 3),
            );
            let mkt = build_tarf_market(as_of, d_max, r_d, Dual::from_f64(q0), v_d);
            let pv = build_tarf_contract(sched, Dual::from_f64(strike0), c_d)
                .price_markov_grid(as_of, s_d, &[], &mkt, &grid_cfg)
                .expect("TARF 2D Markov grid Dual");
            let trace = TarfGreeksTrace {
                price: pv.val(),
                delta: pv.d[0],
                vega: pv.d[1],
                rho: pv.d[2],
                cap_delta: pv.d[3],
                tape_ops: 0,
            };
            let summary = trace.summary();
            ad = trace;
            summary
        },
    );

    // Cross-verify ArenaTape reverse-mode AAD on DatedTarf::price_markov_grid matches Dual<4>
    // to machine tolerance and cleanly clears the ArenaTape guard.
    let aad = {
        let guard = TapeScope::guard_with_capacity(65_536);
        let [s_tv, v_tv, r_tv, c_tv] =
            TapeScope::with_active(|t| [t.input(spot0), t.input(vol0), t.input(r0), t.input(cap0)]);
        let mkt_tv = build_tarf_market(as_of, d_max, r_tv, TapeVar::from_f64(q0), v_tv);
        let pv_tv = build_tarf_contract(&schedule, TapeVar::from_f64(strike0), c_tv)
            .price_markov_grid(as_of, s_tv, &[], &mkt_tv, &grid_cfg)
            .expect("TARF 2D Markov grid TapeVar");
        let mut tape: ArenaTape = guard.stop().expect("active ArenaTape");
        let adj = tape.gradient_from(pv_tv);
        let tr = TarfGreeksTrace {
            price: pv_tv.val(),
            delta: adj.gradient(s_tv),
            vega: adj.gradient(v_tv),
            rho: adj.gradient(r_tv),
            cap_delta: adj.gradient(c_tv),
            tape_ops: tape.len(),
        };
        tape.clear();
        tr
    };

    assert!(aad.tape_ops > 0, "TARF ArenaTape AAD must record ops");
    for (lbl, a, b) in [
        ("primal", ad.price, aad.price),
        ("delta", ad.delta, aad.delta),
        ("vega", ad.vega, aad.vega),
        ("rho", ad.rho, aad.rho),
        ("cap_delta", ad.cap_delta, aad.cap_delta),
    ] {
        let d = (a - b).abs();
        assert!(
            d < 1e-11 * a.abs().max(1.0),
            "Suite 5 Dual vs TapeVar AAD {lbl} diff={d:.3e}"
        );
    }

    let diffs = [
        ("primal", (ad.price - mc.price).abs(), 3e-3),
        ("delta", (ad.delta - mc.delta).abs(), tol),
        ("vega", (ad.vega - mc.vega).abs(), tol),
        ("rho", (ad.rho - mc.rho).abs(), tol),
        ("cap_delta", (ad.cap_delta - mc.cap_delta).abs(), tol),
    ];
    let mut max_diff = 0.0_f64;
    for (lbl, d, lim) in diffs {
        assert!(d < lim, "Suite 5 TARF {lbl} diff={d:.3e} >= {lim:.3e}");
        max_diff = max_diff.max(d);
    }

    patch_row_parity(&mut row, max_diff);
    row
}

def_ordered_forwarders! {
    benchmark_kls_sabr_pde_density_vs_fine_fd => benchmark_kls_sabr_pde_density_vs_fine_fd_ordered,
    benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc => benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc_ordered,
    benchmark_regression_dim_and_mva_vs_nested_var => benchmark_regression_dim_and_mva_vs_nested_var_ordered,
    benchmark_commodity_apo_and_jamshidian_swaption_parity => benchmark_commodity_apo_and_jamshidian_swaption_parity_ordered,
    benchmark_tarf_2d_markov_grid_aad_vs_fd_mc => benchmark_tarf_2d_markov_grid_aad_vs_fd_mc_ordered,
}
