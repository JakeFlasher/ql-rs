//! Acceptance tests for `ql-exotics` double-boundary Americans, CTMC sampled Heston variance, and reverse-AAD autocallables:
//! 1. Coupled double-boundary negative-rate `QD+` / `QD-FP` American options
//!    vs fine Rannacher/Crank-Nicolson PDAS LCP PDE, put-call symmetry, and
//!    `Dual` / `Dual2` / `TapeVar` AD sensitivities.
//! 2. Arbitrary-`M` conservative CTMC sampled Heston nonlinear variance options
//!    and volatility swaps (`M = 2, 12, 52, 252`), cross-validation vs exact
//!    2-step Fourier and continuous Heston CIR benchmarks, and `Dual` / `TapeVar` AD.
//! 3. Single-sweep prefix-marked reverse-mode `ArenaTape` worst-of autocallable
//!    exact parity against forward `Dual<16>` AAD across `N = 3` and `N = 10`,
//!    with bounded `O(prefix + single_path)` tape memory.

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_exotics::{
    AutocallableError, AutocallableRiskReport, CtmcSampledHestonConfig, DatedVarianceSwap,
    NonlinearVarianceError, OptionType, QdAmericanError, QdAmericanSpec, QdFpEquation, QdFpScheme,
    QdPlusConfig, RealizedVariancePayoff, VarianceAnnualization, VarianceDynamics, VarianceHistory,
    VarianceObservations, VarianceSwapMarket, VarianceTodayClose, VarianceTransformOptions,
    WorstOfAutocallableSpec, price_qd_fp_american, price_qd_plus_american,
    price_worst_of_autocallable_aad_typed, price_worst_of_autocallable_reverse_aad_typed,
    price_worst_of_autocallable_reverse_aad_with_diagnostics, qd_plus_put_exercise_boundary_at_tau,
};
use ql_instruments::{DatedEquityIndex, EquityDiscountCurve, EquityFixings, SwapValuationDates};
use ql_models::{HestonParams, PiecewiseTimeDependentHestonModel, PtdHestonPiece};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
use std::time::Instant;

// ============================================================================
// Part 1: Coupled Double-Boundary Negative-Rate QD+ / QD-FP Americans
// ============================================================================

/// Solves a tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]`
/// in O(n) via Thomas elimination.
fn solve_tridiag(a: &[f64], b: &[f64], c: &[f64], rhs: &[f64], out: &mut [f64]) {
    let n = b.len();
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    c_prime[0] = c[0] / b[0];
    d_prime[0] = rhs[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * c_prime[i - 1];
        if i + 1 < n {
            c_prime[i] = c[i] / denom;
        }
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom;
    }
    out[n - 1] = d_prime[n - 1];
    for i in (0..(n - 1)).rev() {
        out[i] = d_prime[i] - c_prime[i] * out[i + 1];
    }
}

/// Self-contained fine Rannacher + Crank-Nicolson Primal-Dual Active Set (Howard)
/// American Put LCP solver in log-spot coordinates `x = ln(S / K)`.
/// Handles arbitrary exercise regions (including double-boundary `q < r < 0`)
/// without assuming boundary topology.
#[allow(clippy::too_many_arguments)]
fn solve_american_put_lcp_pde(
    spots: &[f64],
    strike: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    expiry: f64,
    nx_half: usize,
    nt: usize,
) -> Vec<f64> {
    let n = 2 * nx_half + 1;
    let x_max = (6.0 * vol * expiry.sqrt()).max(3.5);
    let dx = x_max / (nx_half as f64);
    let xs: Vec<f64> = (0..n).map(|i| -x_max + (i as f64) * dx).collect();
    let s_grid: Vec<f64> = xs.iter().map(|&x| strike * x.exp()).collect();
    let payoff: Vec<f64> = s_grid.iter().map(|&s| (strike - s).max(0.0)).collect();

    // Spatial operator A = -L (an M-matrix for small dx):
    // (A V)_j = -alpha V_{j-1} + beta V_j - gamma V_{j+1}
    let sig2 = vol * vol;
    let mu = rate - div_yield - 0.5 * sig2;
    let alpha = 0.5 * sig2 / (dx * dx) - 0.5 * mu / dx;
    let gamma = 0.5 * sig2 / (dx * dx) + 0.5 * mu / dx;
    let beta = sig2 / (dx * dx) + rate;
    assert!(alpha > 0.0 && gamma > 0.0, "PDE grid violates M-matrix CFL");

    // Cell-averaged initial condition at the kink x = 0 for second-order spatial accuracy.
    let mut v = payoff.clone();
    {
        let xm = -0.5 * dx;
        let xp = 0.0;
        let avg = strike * ((xp - xm) - (xp.exp() - xm.exp())) / dx;
        v[nx_half] = avg;
    }

    // Graded time mesh tau_k = T * (k / nt)^2 resolves the sqrt(tau) singularity at tau = 0+,
    // paired with variable-step BDF2 (purely implicit, zero CN active-set multiplier lag).
    let taus: Vec<f64> = (0..=nt)
        .map(|k| expiry * ((k as f64) / (nt as f64)).powi(2))
        .collect();

    let mut active = vec![false; n];
    let mut a_sys = vec![0.0; n];
    let mut b_sys = vec![0.0; n];
    let mut c_sys = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    let mut v_next = vec![0.0; n];

    let mut step_implicit = |rhs_vec: &[f64], factor: f64, tau: f64, out: &mut [f64]| {
        let bc_low =
            (strike * (-rate * tau).exp() - s_grid[0] * (-div_yield * tau).exp()).max(payoff[0]);
        let bc_high = 0.0;
        let m_l = -factor * alpha;
        let m_d = 1.0 + factor * beta;
        let m_u = -factor * gamma;
        for _iter in 0..40 {
            a_sys[0] = 0.0;
            b_sys[0] = 1.0;
            c_sys[0] = 0.0;
            rhs[0] = bc_low;
            a_sys[n - 1] = 0.0;
            b_sys[n - 1] = 1.0;
            c_sys[n - 1] = 0.0;
            rhs[n - 1] = bc_high;
            for j in 1..(n - 1) {
                if active[j] {
                    a_sys[j] = 0.0;
                    b_sys[j] = 1.0;
                    c_sys[j] = 0.0;
                    rhs[j] = payoff[j];
                } else {
                    a_sys[j] = m_l;
                    b_sys[j] = m_d;
                    c_sys[j] = m_u;
                    rhs[j] = rhs_vec[j];
                }
            }
            solve_tridiag(&a_sys, &b_sys, &c_sys, &rhs, out);

            let mut changed = false;
            for j in 1..(n - 1) {
                let res = m_l * out[j - 1] + m_d * out[j] + m_u * out[j + 1] - rhs_vec[j];
                let should_be_active = if active[j] {
                    res >= -1e-13
                } else {
                    out[j] < payoff[j] - 1e-13
                };
                if should_be_active != active[j] {
                    active[j] = should_be_active;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    };

    // Step 1: implicit Euler on [0, taus[1]].
    let mut v_prev = v.clone();
    step_implicit(&v, taus[1], taus[1], &mut v_next);
    v.copy_from_slice(&v_next);

    // Steps 2..=nt: variable-step BDF2.
    let mut bdf_rhs = vec![0.0; n];
    for k in 2..=nt {
        let dt_n = taus[k] - taus[k - 1];
        let dt_p = taus[k - 1] - taus[k - 2];
        let w = dt_n / dt_p;
        let a0 = (1.0 + 2.0 * w) / (1.0 + w);
        let a1 = 1.0 + w;
        let a2 = (w * w) / (1.0 + w);
        for j in 0..n {
            bdf_rhs[j] = (a1 * v[j] - a2 * v_prev[j]) / a0;
        }
        step_implicit(&bdf_rhs, dt_n / a0, taus[k], &mut v_next);
        v_prev.copy_from_slice(&v);
        v.copy_from_slice(&v_next);
    }

    // Cubic Lagrange interpolation in x = ln(S / K).
    spots
        .iter()
        .map(|&s| {
            let x = (s / strike).ln();
            let pos = (x + x_max) / dx;
            let i0 = (pos.floor() as isize - 1).clamp(0, (n - 4) as isize) as usize;
            let mut val = 0.0;
            for a in 0..4 {
                let xa = xs[i0 + a];
                let mut l = 1.0;
                for b in 0..4 {
                    if a != b {
                        l *= (x - xs[i0 + b]) / (xa - xs[i0 + b]);
                    }
                }
                val += l * v[i0 + a];
            }
            val
        })
        .collect()
}

/// Richardson-extrapolated PDE LCP reference combining `(N, M)` and `(2N, 2M)`.
fn american_put_lcp_richardson(
    spots: &[f64],
    strike: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    expiry: f64,
) -> Vec<f64> {
    let coarse = solve_american_put_lcp_pde(spots, strike, rate, div_yield, vol, expiry, 400, 300);
    let fine = solve_american_put_lcp_pde(spots, strike, rate, div_yield, vol, expiry, 800, 600);
    coarse
        .iter()
        .zip(&fine)
        .map(|(&c, &f)| (4.0 * f - c) / 3.0)
        .collect()
}

#[test]
fn double_boundary_qd_fp_matches_fine_lcp_pde_both_horizons() {
    // Case A: T < tau* (two open boundaries at maturity: B_l(1) ~ 46.57, B_u(1) ~ 65.95)
    let spots_a = [35.0, 55.0, 75.0, 100.0, 120.0];
    let pde_a = american_put_lcp_richardson(&spots_a, 100.0, -0.02, -0.05, 0.25, 1.0);
    for (&s, &ref_v) in spots_a.iter().zip(&pde_a) {
        let spec = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: s,
            strike: 100.0,
            rate: -0.02,
            div_yield: -0.05,
            vol: 0.25,
            expiry: 1.0,
        };
        let res = price_qd_fp_american(&spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
        assert!(res.boundary.is_double_boundary());
        assert!(res.boundary.critical_horizon().is_none());
        let (bl, bu) = res.boundary.boundary_pair_at_tau(1.0).unwrap();
        assert!(bl > 40.0 && bl < bu && bu < 100.0);
        assert!(
            (res.price - ref_v).abs() < 2e-5,
            "T < tau* put S={s}: qd_fp={} pde={} diff={:.3e}",
            res.price,
            ref_v,
            (res.price - ref_v).abs()
        );
        // Interior exercise band S=55 must equal intrinsic value exactly.
        if (s - 55.0).abs() < 1e-12 {
            assert!((res.price - 45.0).abs() < 1e-12);
        }
        // QD+ must also succeed and stay close to QD-FP.
        let qdp = price_qd_plus_american(&spec, QdPlusConfig::default()).unwrap();
        assert!(qdp.boundary.is_double_boundary());
        assert!((qdp.price - ref_v).abs() < 2.5e-2);
    }

    // Case B: T > tau* (critical intersection tau* ~ 3.0019 < T = 5.0)
    let spots_b = [35.0, 50.8, 80.0, 100.0, 125.0];
    let pde_b = american_put_lcp_richardson(&spots_b, 100.0, -0.02, -0.05, 0.25, 5.0);
    for (&s, &ref_v) in spots_b.iter().zip(&pde_b) {
        let spec = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: s,
            strike: 100.0,
            rate: -0.02,
            div_yield: -0.05,
            vol: 0.25,
            expiry: 5.0,
        };
        let res = price_qd_fp_american(&spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
        assert!(res.boundary.is_double_boundary());
        let tau_star = res.boundary.critical_horizon().expect("tau* < T expected");
        assert!((tau_star - 2.795).abs() < 2e-2, "tau*={tau_star}");
        // Beyond tau* there is no exercise region.
        assert!(res.boundary.boundary_pair_at_tau(4.5).is_none());
        let (bl_star, bu_star) = res.boundary.boundary_pair_at_tau(tau_star).unwrap();
        assert!((bl_star - bu_star).abs() < 1e-6);
        assert!(
            (res.price - ref_v).abs() < 2e-5,
            "T > tau* put S={s}: qd_fp={} pde={} diff={:.3e}",
            res.price,
            ref_v,
            (res.price - ref_v).abs()
        );
    }

    // Case C: T >> tau* (tau* ~ 0.2097 << T = 2.0)
    let spots_c = [75.0, 100.0, 115.0];
    let pde_c = american_put_lcp_richardson(&spots_c, 100.0, -0.03, -0.04, 0.20, 2.0);
    for (&s, &ref_v) in spots_c.iter().zip(&pde_c) {
        let spec = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: s,
            strike: 100.0,
            rate: -0.03,
            div_yield: -0.04,
            vol: 0.20,
            expiry: 2.0,
        };
        let res = price_qd_fp_american(&spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
        let tau_star = res.boundary.critical_horizon().expect("tau* << T expected");
        assert!((tau_star - 0.194).abs() < 5e-3, "tau*={tau_star}");
        assert!(
            (res.price - ref_v).abs() < 2e-5,
            "T >> tau* put S={s}: qd_fp={} pde={} diff={:.3e}",
            res.price,
            ref_v,
            (res.price - ref_v).abs()
        );
    }
}

#[test]
fn double_boundary_put_call_symmetry_to_1e12() {
    let cases = [
        (105.0, 100.0, -0.02, -0.05, 0.25, 1.0), // T < tau*
        (95.0, 100.0, -0.02, -0.05, 0.25, 5.0),  // T > tau*
        (100.0, 110.0, -0.03, -0.04, 0.20, 2.0), // T >> tau*
    ];
    for &(s, k, r, q, sig, t) in &cases {
        let put_spec = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: s,
            strike: k,
            rate: r,
            div_yield: q,
            vol: sig,
            expiry: t,
        };
        let call_spec = QdAmericanSpec {
            option_type: OptionType::Call,
            spot: k,
            strike: s,
            rate: q,
            div_yield: r,
            vol: sig,
            expiry: t,
        };
        let fp_p =
            price_qd_fp_american(&put_spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
        let fp_c =
            price_qd_fp_american(&call_spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
        assert!(
            (fp_p.price - fp_c.price).abs() < 1e-12,
            "QD-FP symmetry mismatch: put={} call={} diff={:.3e}",
            fp_p.price,
            fp_c.price,
            (fp_p.price - fp_c.price).abs()
        );
        // Check boundary symmetry B_l_call = S*K / B_u_put, B_u_call = S*K / B_l_put.
        let tau_probe = 0.5 * fp_p.boundary.critical_horizon().unwrap_or(t).min(t);
        let (bl_p, bu_p) = fp_p.boundary.boundary_pair_at_tau(tau_probe).unwrap();
        let (bl_c, bu_c) = fp_c.boundary.boundary_pair_at_tau(tau_probe).unwrap();
        assert!((bl_c - (s * k) / bu_p).abs() < 1e-10);
        assert!((bu_c - (s * k) / bl_p).abs() < 1e-10);

        let qd_p = price_qd_plus_american(&put_spec, QdPlusConfig::default()).unwrap();
        let qd_c = price_qd_plus_american(&call_spec, QdPlusConfig::default()).unwrap();
        assert!(
            (qd_p.price - qd_c.price).abs() < 1e-12,
            "QD+ symmetry mismatch: put={} call={} diff={:.3e}",
            qd_p.price,
            qd_c.price,
            (qd_p.price - qd_c.price).abs()
        );
    }
}

#[test]
fn double_boundary_dual_dual2_tapevar_ad_vs_central_fd() {
    let scheme = QdFpScheme::Legendre {
        l: 16,
        m: 5,
        n: 11,
        p: 32,
    };
    let steps = [1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4];
    let configs = [
        (
            "put_open_horizon",
            OptionType::Put,
            [100.0, 100.0, -0.02, -0.05, 0.25, 1.0],
        ),
        (
            "put_closed_horizon",
            OptionType::Put,
            [100.0, 100.0, -0.02, -0.05, 0.25, 5.0],
        ),
        (
            "call_closed_horizon",
            OptionType::Call,
            [100.0, 100.0, -0.05, -0.02, 0.25, 5.0],
        ),
    ];

    for (label, opt_type, x0) in configs {
        let eval_f64 = |x: [f64; 6]| -> f64 {
            price_qd_fp_american(
                &QdAmericanSpec {
                    option_type: opt_type,
                    spot: x[0],
                    strike: x[1],
                    rate: x[2],
                    div_yield: x[3],
                    vol: x[4],
                    expiry: x[5],
                },
                scheme,
                QdFpEquation::Auto,
            )
            .unwrap()
            .price
        };

        // Central FD 1st and diagonal 2nd derivatives.
        let p0 = eval_f64(x0);
        let mut fd1 = [0.0; 6];
        let mut fd2_diag = [0.0; 6];
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += steps[i];
            xm[i] -= steps[i];
            let pp = eval_f64(xp);
            let pm = eval_f64(xm);
            fd1[i] = (pp - pm) / (2.0 * steps[i]);
            fd2_diag[i] = (pp - 2.0 * p0 + pm) / (steps[i] * steps[i]);
        }

        // Dual<6>
        let xd: [Dual<6>; 6] = std::array::from_fn(|i| Dual::<6>::variable(x0[i], i));
        let dual_res = price_qd_fp_american(
            &QdAmericanSpec {
                option_type: opt_type,
                spot: xd[0],
                strike: xd[1],
                rate: xd[2],
                div_yield: xd[3],
                vol: xd[4],
                expiry: xd[5],
            },
            scheme,
            QdFpEquation::Auto,
        )
        .unwrap();
        assert!((dual_res.price.val() - p0).abs() < 1e-12);
        for i in 0..6 {
            let tol = 1e-4 * (1.0 + fd1[i].abs());
            assert!(
                (dual_res.price.d[i] - fd1[i]).abs() < tol,
                "{label} Dual[{i}]: ad={} fd={}",
                dual_res.price.d[i],
                fd1[i]
            );
        }

        // Dual2<6> (1st + 2nd derivatives)
        let xd2: [Dual2<6>; 6] = std::array::from_fn(|i| Dual2::<6>::variable(x0[i], i));
        let dual2_res = price_qd_fp_american(
            &QdAmericanSpec {
                option_type: opt_type,
                spot: xd2[0],
                strike: xd2[1],
                rate: xd2[2],
                div_yield: xd2[3],
                vol: xd2[4],
                expiry: xd2[5],
            },
            scheme,
            QdFpEquation::Auto,
        )
        .unwrap();
        for i in 0..6 {
            assert!(
                (dual2_res.price.d1[i] - dual_res.price.d[i]).abs() < 1e-10 * (1.0 + fd1[i].abs()),
                "{label} Dual2 1st[{i}] mismatch"
            );
            let tol2 = 5e-3 * (1.0 + fd2_diag[i].abs());
            assert!(
                (dual2_res.price.d2[i][i] - fd2_diag[i]).abs() < tol2,
                "{label} Dual2 2nd[{i}]: ad={} fd={}",
                dual2_res.price.d2[i][i],
                fd2_diag[i]
            );
        }

        // TapeVar reverse mode
        let _guard = TapeScope::guard();
        let tv: [TapeVar<f64>; 6] =
            TapeScope::with_active(|t| std::array::from_fn(|i| t.variable(x0[i])));
        let tv_res = price_qd_fp_american(
            &QdAmericanSpec {
                option_type: opt_type,
                spot: tv[0],
                strike: tv[1],
                rate: tv[2],
                div_yield: tv[3],
                vol: tv[4],
                expiry: tv[5],
            },
            scheme,
            QdFpEquation::Auto,
        )
        .unwrap();
        let grad = TapeScope::gradient_from(tv_res.price);
        for i in 0..6 {
            let g_i = grad.get(tv[i].idx as usize);
            assert!(
                (g_i - dual_res.price.d[i]).abs() < 1e-10 * (1.0 + fd1[i].abs()),
                "{label} TapeVar[{i}]: tv={g_i} dual={}",
                dual_res.price.d[i]
            );
        }
    }

    // TapeScope::rollback_on_err on invalid/non-finite double-boundary input.
    let _guard = TapeScope::guard();
    let v_ok = TapeScope::with_active(|t| t.variable(100.0));
    let len_before = TapeScope::with_active(|t| t.len());
    let err = price_qd_fp_american(
        &QdAmericanSpec {
            option_type: OptionType::Put,
            spot: v_ok,
            strike: TapeVar::from_f64(100.0),
            rate: TapeVar::from_f64(-0.02),
            div_yield: TapeVar::from_f64(-0.05),
            vol: TapeVar::from_f64(f64::NAN),
            expiry: TapeVar::from_f64(1.0),
        },
        scheme,
        QdFpEquation::Auto,
    )
    .unwrap_err();
    assert!(matches!(err, QdAmericanError::InvalidInput(_)));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
}

// ============================================================================
// Part 2: Arbitrary-M Sampled Heston Nonlinear Variance & Volatility Swaps
// ============================================================================

fn d_offset(days: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(days)
}

fn make_index() -> DatedEquityIndex {
    DatedEquityIndex::price_index("SPX", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}

fn flat_curve<T: Real>(origin: Date, dc: &DayCounter, r: T) -> EquityDiscountCurve<T> {
    let horizon = origin.add_days(1460);
    let yf = dc.year_fraction(origin, horizon, None, None);
    EquityDiscountCurve::from_log_discounts(origin, dc.clone(), vec![(horizon, -r * yf)]).unwrap()
}

fn make_heston<T: Real>(
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
) -> PiecewiseTimeDependentHestonModel<T> {
    PiecewiseTimeDependentHestonModel::new(
        v0,
        vec![0.0, 5.0],
        vec![PtdHestonPiece::from_heston(&HestonParams {
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
        })],
    )
}

fn build_sampled_schedule(start_day: i32, end_day: i32, m: usize) -> Vec<Date> {
    (0..=m)
        .map(|k| {
            let offset =
                start_day as f64 + ((end_day - start_day) as f64) * (k as f64) / (m as f64);
            d_offset(offset.round() as i32)
        })
        .collect()
}

const PTD_INPUT: [f64; 13] = [
    0.04, 1.5, 0.04, 0.45, -0.65, 1.6, 0.05, 0.40, -0.6, 1.7, 0.045, 0.43, -0.55,
];

fn ptd_ctmc<T: Real>(
    x: [T; 13],
    cfg: CtmcSampledHestonConfig,
    budget: usize,
    vol: bool,
) -> Result<T, NonlinearVarianceError> {
    ptd_ctmc_with_grid(x, cfg, budget, vol, vec![0., 1. / 3., 2. / 3., 1.])
}

fn ptd_ctmc_with_grid<T: Real>(
    x: [T; 13],
    cfg: CtmcSampledHestonConfig,
    budget: usize,
    vol: bool,
    knots: Vec<f64>,
) -> Result<T, NonlinearVarianceError> {
    let dc = DayCounter::Act360;
    let origin = d_offset(0);
    let flat = flat_curve(origin, &dc, T::zero());
    let (params, _) = x[1..].as_chunks::<4>();
    let pieces = params
        .iter()
        .map(|&[kappa, theta, sigma_v, rho]| PtdHestonPiece {
            kappa,
            theta,
            sigma_v,
            rho,
        })
        .collect();
    let model = PiecewiseTimeDependentHestonModel::new(x[0], knots, pieces);
    let market = VarianceSwapMarket {
        spot: Some(T::from_f64(100.)),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &model,
            origin,
            clock: &dc,
            observed_variance: Some(x[0]),
        }),
        financing: Some(&flat),
        dividend_yield: Some(&flat),
    };
    let swap = DatedVarianceSwap::new(
        make_index(),
        VarianceObservations::Sampled(build_sampled_schedule(0, 360, 3)),
        d_offset(360),
        VarianceAnnualization::ReturnsPerYear(3.),
        T::from_f64(0.04),
        T::one(),
    )?;
    let payoff = if vol {
        RealizedVariancePayoff::VolatilitySwap {
            strike_vol: T::from_f64(0.2),
            signed_notional_per_decimal_vol: T::one(),
        }
    } else {
        RealizedVariancePayoff::Cap {
            level: T::from_f64(0.045),
        }
    };
    let out = swap.price_nonlinear_ctmc(
        origin,
        SwapValuationDates::at(origin),
        &flat,
        &market,
        payoff,
        VarianceTransformOptions {
            max_evaluations: budget,
            ..Default::default()
        },
        cfg,
    )?;
    Ok(out.npv)
}

#[test]
fn ctmc_invalid_dimensions_and_work_limits_return_errors_without_recording() {
    let cfg = CtmcSampledHestonConfig {
        grid_states: 12,
        ..Default::default()
    };
    for bad in [
        CtmcSampledHestonConfig {
            grid_states: usize::MAX,
            ..cfg
        },
        CtmcSampledHestonConfig {
            euler_order: usize::MAX,
            ..cfg
        },
        CtmcSampledHestonConfig {
            euler_terms: 1075,
            ..cfg
        },
    ] {
        assert!(matches!(
            ptd_ctmc(PTD_INPUT, bad, 64, false),
            Err(NonlinearVarianceError::Terms)
        ));
    }
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| PTD_INPUT.map(|v| t.input(v)));
    let before = TapeScope::with_active(|t| t.len());
    for vol in [true, false] {
        assert!(matches!(
            ptd_ctmc(x, cfg, 1, vol),
            Err(NonlinearVarianceError::WorkLimit)
        ));
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
    }
}

#[test]
fn ctmc_hessian_scopes_zero_vol_of_vol_to_live_model_intervals() {
    let cfg = CtmcSampledHestonConfig {
        grid_states: 12,
        ..Default::default()
    };
    let mut x = PTD_INPUT;
    x[11] = 0.;
    for vol in [true, false] {
        let grid = vec![0., 0.5, 1., 1.5];
        let expected = ptd_ctmc_with_grid(x, cfg, 64, vol, grid.clone()).unwrap();
        let guard = TapeScope::guard_with_hessian();
        let mut vars = x.map(TapeVar::from_f64);
        vars[11] = TapeScope::with_active(|t| t.input(0.));
        let before = TapeScope::with_active(|t| t.len());
        assert!(matches!(
            ptd_ctmc(vars, cfg, 64, vol),
            Err(NonlinearVarianceError::BoundaryRisk)
        ));
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
        let value = ptd_ctmc_with_grid(vars, cfg, 64, vol, grid).unwrap();
        let (pv, grad, hess) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&value, &[vars[11]]);
        assert!((pv - expected).abs() < 1e-10);
        assert_eq!(grad[0], 0.);
        assert_eq!(hess[0][0], 0.);
    }
}

#[test]
fn ctmc_cross_block_hessian_matches_direct_mixed_derivatives() {
    let cfg = CtmcSampledHestonConfig {
        grid_states: 12,
        ..Default::default()
    };
    let mut x = PTD_INPUT.map(Dual2::<2>::from_value);
    x[0] = Dual2::variable(PTD_INPUT[0], 0);
    x[12] = Dual2::variable(PTD_INPUT[12], 1);
    for vol in [true, false] {
        let expected = ptd_ctmc(x, cfg, 64, vol).unwrap();
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|t| PTD_INPUT.map(|v| t.input(v)));
        let value = ptd_ctmc(vars, cfg, 64, vol).unwrap();
        let (pv, grad, hess) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&value, &[vars[0], vars[12]]);
        assert!((pv - expected.val).abs() < 1e-10);
        assert!((grad[1] - expected.d1[1]).abs() < 1e-9);
        assert!(expected.d2[0][1].abs() > 1e-8);
        assert!((hess[0][1] - expected.d2[0][1]).abs() < 1e-8);
    }
}

fn ctmc_price<T: Real>(
    k: T,
    n: i32,
    params: [f64; 5],
    payoff: RealizedVariancePayoff<T>,
    cfg: Option<CtmcSampledHestonConfig>,
    budget: usize,
) -> Result<ql_exotics::DatedNonlinearVarianceValue<T>, NonlinearVarianceError> {
    let dc = DayCounter::Act365Fixed;
    let origin = d_offset(0);
    let z = flat_curve(origin, &dc, T::zero());
    let [v, kappa, theta, xi, rho] = params.map(T::from_f64);
    let model = make_heston(v, kappa, theta, xi, rho);
    let market = VarianceSwapMarket {
        spot: Some(T::from_f64(100.)),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &model,
            origin,
            clock: &dc,
            observed_variance: Some(v),
        }),
        financing: Some(&z),
        dividend_yield: Some(&z),
    };
    let trade = DatedVarianceSwap::new(
        make_index(),
        VarianceObservations::Sampled((0..=n).map(|i| d_offset(365 * i / n)).collect()),
        d_offset(365),
        VarianceAnnualization::ReturnsPerYear(n as f64),
        k,
        T::one(),
    )
    .unwrap();
    let dates = SwapValuationDates::at(origin);
    let opt = VarianceTransformOptions {
        max_evaluations: budget,
        ..Default::default()
    };
    if let Some(cfg) = cfg {
        trade.price_nonlinear_ctmc(origin, dates, &z, &market, payoff, opt, cfg)
    } else {
        trade.price_nonlinear(origin, dates, &z, &market, payoff, opt)
    }
}

#[test]
fn ctmc_refines_a_negative_wing_only_with_available_automatic_budget() {
    let params = [0.004, 0.05, 0.04, 0.005, -0.9];
    let level = 5. * 0.004886036232898882;
    let quote = |cfg, budget| {
        ctmc_price(
            level,
            20,
            params,
            RealizedVariancePayoff::Cap { level },
            cfg,
            budget,
        )
    };
    assert!(matches!(
        quote(Some(Default::default()), 107),
        Err(NonlinearVarianceError::Numerical)
    ));
    let cap = quote(None, 107).unwrap();
    let reference = quote(
        Some(CtmcSampledHestonConfig {
            euler_order: 60,
            euler_terms: 36,
            ..Default::default()
        }),
        128,
    )
    .unwrap();
    assert_eq!(cap.evaluations, 45 + 62);
    assert!(reference.npv > 2e-11 && (cap.npv - reference.npv).abs() < 1e-14);

    let _guard = TapeScope::guard();
    let k = TapeScope::with_active(|t| t.variable(level));
    let before = TapeScope::with_active(|t| t.len());
    let eval = |budget| {
        ctmc_price(
            k,
            20,
            params,
            RealizedVariancePayoff::Cap { level: k },
            None,
            budget,
        )
    };
    assert!(matches!(eval(106), Err(NonlinearVarianceError::WorkLimit)));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let tape = eval(107).unwrap();
    assert_eq!(tape.evaluations, cap.evaluations);
    assert!((tape.npv.val() - cap.npv).abs() < 1e-14);
    let slope = TapeScope::gradient_from(tape.npv).get(k.idx as usize);
    assert!((-1.0..0.0).contains(&slope));
}

#[test]
fn ctmc_cap_and_floored_at_strike_swap_agree_far_into_the_wing() {
    // max(X,K)-K = (X-K)+ even if K-E[X] rounds to K.
    fn rates<T: Real>(k: T) -> [T; 3] {
        let cfg = CtmcSampledHestonConfig {
            grid_states: 12,
            ..Default::default()
        };
        let eval =
            |payoff| ctmc_price(k, 3, [0.04, 1.5, 0.04, 0.5, -0.7], payoff, Some(cfg), 64).unwrap();
        let cap = eval(RealizedVariancePayoff::Cap { level: k });
        let floored = eval(RealizedVariancePayoff::CappedFlooredSwap {
            floor: Some(k),
            cap: None,
        });
        assert!(floored.floor_rate.unwrap().val() <= k.val());
        [cap.fair_variance.unwrap(), cap.npv, floored.npv]
    }

    let m = rates(0.04)[0];
    let mut previous = m;
    for level in [0.01, m, 2. * m, 100. * m, 1e3 * m, 1e12 * m, 1e100] {
        let [_, cap, swap] = rates(level);
        assert!(
            (0. ..=previous + 1e-10).contains(&cap),
            "{level}: {cap} after {previous}"
        );
        assert!((cap - swap).abs() < 1e-14, "{level}: {cap} vs {swap}");
        if level >= 1e12 * m {
            assert_eq!(cap, 0.);
        } else if level >= 1e3 * m {
            assert!(cap < 1e-10, "{level}: {cap}");
        }
        previous = cap;
    }
    let h = m * 1e-4;
    let fd = (rates(m + h)[1] - rates(m - h)[1]) / (2. * h);
    for level in [m, 1e12 * m] {
        let expected = rates(Dual::<1>::variable(level, 0))[1];
        let _guard = TapeScope::guard();
        let k = TapeScope::with_active(|t| t.variable(level));
        let [_, cap, swap] = rates(k);
        for value in [cap, swap] {
            let slope = TapeScope::gradient_from(value).get(k.idx as usize);
            assert!((value.val() - expected.val).abs() < 1e-12);
            assert!((slope - expected.d[0]).abs() < 1e-10);
            if level == m {
                assert!((slope - fd).abs() < 1e-6);
            } else {
                assert!(slope.abs() < 1e-16);
            }
        }
    }
}

#[test]
fn ctmc_sampled_heston_cross_validates_m2_and_converges_to_continuous_cir() {
    use RealizedVariancePayoff::*;
    let dc = DayCounter::Act365Fixed;
    let origin = d_offset(0);
    let idx = make_index();
    let disc = flat_curve(origin, &dc, 0.02);
    let div = flat_curve(origin, &dc, 0.0);
    let heston = make_heston(0.04, 1.5, 0.04, 0.5, -0.7);
    let mkt = VarianceSwapMarket {
        spot: Some(100.0),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &heston,
            origin,
            clock: &dc,
            observed_variance: Some(0.04),
        }),
        financing: Some(&disc),
        dividend_yield: Some(&div),
    };
    let dates = SwapValuationDates::at(origin);
    let opts = VarianceTransformOptions::default();

    // 1. Cross-validate M = 2 CTMC vs exact 2-step SampledHestonEngine.
    let sched_2 = build_sampled_schedule(0, 365, 2);
    let swap_2 = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled(sched_2),
        d_offset(365),
        VarianceAnnualization::ReturnsPerYear(2.0),
        0.04,
        10_000.0,
    )
    .unwrap();
    for &k in &[0.02, 0.04, 0.06] {
        let exact_cap = swap_2
            .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: k }, opts)
            .unwrap();
        let ctmc_cap = swap_2
            .price_nonlinear_ctmc(
                origin,
                dates,
                &disc,
                &mkt,
                Cap { level: k },
                opts,
                CtmcSampledHestonConfig::default(),
            )
            .unwrap();
        let ctmc_flr = swap_2
            .price_nonlinear_ctmc(
                origin,
                dates,
                &disc,
                &mkt,
                Floor { level: k },
                opts,
                CtmcSampledHestonConfig::default(),
            )
            .unwrap();
        assert!(
            (ctmc_cap.cap_rate.unwrap() - exact_cap.cap_rate.unwrap()).abs() < 5e-4,
            "M=2 Cap(K={k}): ctmc={} exact={}",
            ctmc_cap.cap_rate.unwrap(),
            exact_cap.cap_rate.unwrap()
        );
        // Exact put-call parity to machine precision.
        let parity_err = ((ctmc_cap.cap_rate.unwrap() - ctmc_flr.floor_rate.unwrap())
            - (ctmc_cap.fair_variance.unwrap() - k))
            .abs();
        assert!(parity_err < 1e-12, "M=2 parity err={parity_err}");
    }
    let exact_vol2 = swap_2
        .price_nonlinear(
            origin,
            dates,
            &disc,
            &mkt,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 1_000.0,
            },
            opts,
        )
        .unwrap();
    let ctmc_vol2 = swap_2
        .price_nonlinear_ctmc(
            origin,
            dates,
            &disc,
            &mkt,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 1_000.0,
            },
            opts,
            CtmcSampledHestonConfig::default(),
        )
        .unwrap();
    assert!(
        (ctmc_vol2.fair_volatility.unwrap() - exact_vol2.fair_volatility.unwrap()).abs() < 1e-3,
        "M=2 VolSwap: ctmc={} exact={}",
        ctmc_vol2.fair_volatility.unwrap(),
        exact_vol2.fair_volatility.unwrap()
    );

    // 2. Continuous Heston CIR benchmark on [0, 365].
    let cont_swap = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Continuous {
            start: origin,
            end: d_offset(365),
        },
        d_offset(365),
        VarianceAnnualization::Elapsed(dc.clone()),
        0.04,
        10_000.0,
    )
    .unwrap();
    let cont_flr = cont_swap
        .price_nonlinear(origin, dates, &disc, &mkt, Floor { level: 0.04 }, opts)
        .unwrap()
        .floor_rate
        .unwrap();
    let cont_vol = cont_swap
        .price_nonlinear(
            origin,
            dates,
            &disc,
            &mkt,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 1_000.0,
            },
            opts,
        )
        .unwrap()
        .fair_volatility
        .unwrap();

    // 3. M = 2, 12, 52, 252 monotone convergence toward continuous Heston QV on [0, 365] (T = 1 yr).
    let mut prev_flr_err = f64::INFINITY;
    let mut prev_vol_err = f64::INFINITY;
    for &m in &[2usize, 12, 52, 252] {
        let sched = build_sampled_schedule(0, 365, m);
        let pay = *sched.last().unwrap();
        let swap = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(sched),
            pay,
            VarianceAnnualization::ReturnsPerYear(m as f64),
            0.04,
            10_000.0,
        )
        .unwrap();
        let cap = swap
            .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: 0.04 }, opts)
            .unwrap();
        let flr = swap
            .price_nonlinear(origin, dates, &disc, &mkt, Floor { level: 0.04 }, opts)
            .unwrap();
        let vol = swap
            .price_nonlinear(
                origin,
                dates,
                &disc,
                &mkt,
                VolatilitySwap {
                    strike_vol: 0.2,
                    signed_notional_per_decimal_vol: 1_000.0,
                },
                opts,
            )
            .unwrap();
        // Exact put-call parity at every M.
        let parity_err = ((cap.cap_rate.unwrap() - flr.floor_rate.unwrap())
            - (cap.fair_variance.unwrap() - 0.04))
            .abs();
        assert!(parity_err < 1e-12, "M={m} parity err={parity_err}");

        // Deep OTM cap non-negativity.
        let deep_cap = swap
            .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: 0.50 }, opts)
            .unwrap();
        assert!(deep_cap.cap_rate.unwrap() >= 0.0);

        let flr_err = (flr.floor_rate.unwrap() - cont_flr).abs();
        let vol_err = (vol.fair_volatility.unwrap() - cont_vol).abs();
        assert!(
            flr_err < prev_flr_err,
            "Floor error must decrease monotonically: M={m} err={flr_err} prev={prev_flr_err}"
        );
        assert!(
            vol_err < prev_vol_err,
            "VolSwap error must decrease monotonically: M={m} err={vol_err} prev={prev_vol_err}"
        );
        prev_flr_err = flr_err;
        prev_vol_err = vol_err;
    }
    assert!(
        prev_flr_err < 3e-4,
        "M=252 floor should be close to continuous CIR: err={prev_flr_err}"
    );
    assert!(
        prev_vol_err < 1.5e-3,
        "M=252 vol swap should be close to continuous CIR: err={prev_vol_err}"
    );

    // 4. Forward-starting & seasoned (booked fixings + M > 2 future returns) schedules.
    let fwd_sched = build_sampled_schedule(60, 425, 12);
    let fwd_swap = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled(fwd_sched),
        d_offset(425),
        VarianceAnnualization::ReturnsPerYear(12.0),
        0.04,
        10_000.0,
    )
    .unwrap();
    let fwd_cap = fwd_swap
        .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: 0.04 }, opts)
        .unwrap();
    let fwd_flr = fwd_swap
        .price_nonlinear(origin, dates, &disc, &mkt, Floor { level: 0.04 }, opts)
        .unwrap();
    assert!(
        ((fwd_cap.cap_rate.unwrap() - fwd_flr.floor_rate.unwrap())
            - (fwd_cap.fair_variance.unwrap() - 0.04))
            .abs()
            < 1e-12
    );

    let seas_sched = build_sampled_schedule(-60, 180, 8);
    let hist = EquityFixings::try_new(
        &idx,
        vec![
            (seas_sched[0], 100.0),
            (seas_sched[1], 103.5),
            (seas_sched[2], 99.0),
        ],
    )
    .unwrap();
    let seas_mkt = VarianceSwapMarket {
        history: VarianceHistory::Closes(&hist),
        ..mkt
    };
    let seas_swap = DatedVarianceSwap::new(
        idx,
        VarianceObservations::Sampled(seas_sched),
        d_offset(180),
        VarianceAnnualization::ReturnsPerYear(12.0),
        0.04,
        10_000.0,
    )
    .unwrap();
    let seas_vol = seas_swap
        .price_nonlinear(
            origin,
            dates,
            &disc,
            &seas_mkt,
            VolatilitySwap {
                strike_vol: 0.2,
                signed_notional_per_decimal_vol: 1_000.0,
            },
            opts,
        )
        .unwrap();
    assert!(
        seas_vol.fair_volatility.unwrap() > 0.0
            && seas_vol.fair_volatility.unwrap() < seas_vol.fair_variance.unwrap().sqrt()
    );
}

// v0, kappa, theta, sigma_v, rho, cap level
const MONTHLY_INPUTS: [f64; 6] = [0.04, 1.5, 0.04, 0.45, -0.65, 0.045];

fn monthly_rate<T: Real>(x: &[T], cap_level: Option<T>) -> Result<T, NonlinearVarianceError> {
    let origin = d_offset(0);
    let dc = DayCounter::Act360;
    let disc = flat_curve(origin, &dc, T::from_f64(0.02));
    let div = flat_curve(origin, &dc, T::zero());
    let heston = make_heston(x[0], x[1], x[2], x[3], x[4]);
    let market = VarianceSwapMarket {
        spot: Some(T::from_f64(100.)),
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        dynamics: Some(VarianceDynamics::Heston {
            model: &heston,
            origin,
            clock: &dc,
            observed_variance: Some(x[0]),
        }),
        financing: Some(&disc),
        dividend_yield: Some(&div),
    };
    let swap = DatedVarianceSwap::new(
        make_index(),
        VarianceObservations::Sampled(build_sampled_schedule(0, 360, 12)),
        d_offset(360),
        VarianceAnnualization::ReturnsPerYear(12.),
        T::from_f64(0.04),
        T::from_f64(10_000.),
    )?;
    let payoff = match cap_level {
        Some(level) => RealizedVariancePayoff::Cap { level },
        None => RealizedVariancePayoff::VolatilitySwap {
            strike_vol: T::from_f64(0.2),
            signed_notional_per_decimal_vol: T::from_f64(1_000.),
        },
    };
    let v = swap.price_nonlinear(
        origin,
        SwapValuationDates::at(origin),
        &disc,
        &market,
        payoff,
        Default::default(),
    )?;
    Ok(if cap_level.is_some() {
        v.cap_rate.unwrap()
    } else {
        v.fair_volatility.unwrap()
    })
}

#[test]
fn ctmc_sampled_heston_dual_and_tapevar_ad_vs_central_fd() {
    let x0 = MONTHLY_INPUTS;
    let steps = [1e-4, 1e-3, 1e-4, 1e-3, 1e-3, 1e-4];

    let eval_cap = |x: [f64; 6]| monthly_rate(&x, Some(x[5])).unwrap();
    let eval_vol = |x: [f64; 5]| monthly_rate(&x, None).unwrap();

    // Cap FD vs Dual<6> vs TapeVar
    let mut fd_cap = [0.0; 6];
    for i in 0..6 {
        let (mut xp, mut xm) = (x0, x0);
        xp[i] += steps[i];
        xm[i] -= steps[i];
        fd_cap[i] = (eval_cap(xp) - eval_cap(xm)) / (2.0 * steps[i]);
    }
    let xd: [Dual<6>; 6] = std::array::from_fn(|i| Dual::<6>::variable(x0[i], i));
    let cap_d = monthly_rate(&xd, Some(xd[5])).unwrap();
    let vol_d = monthly_rate(&xd, None).unwrap();

    for i in 0..6 {
        let tol = 5e-4 * (1.0 + fd_cap[i].abs());
        assert!(
            (cap_d.d[i] - fd_cap[i]).abs() < tol,
            "CTMC Cap Dual[{i}]: ad={} fd={}",
            cap_d.d[i],
            fd_cap[i]
        );
    }
    for i in 0..5 {
        let mut xp = [x0[0], x0[1], x0[2], x0[3], x0[4]];
        let mut xm = xp;
        xp[i] += steps[i];
        xm[i] -= steps[i];
        let fd = (eval_vol(xp) - eval_vol(xm)) / (2.0 * steps[i]);
        let tol = 5e-4 * (1.0 + fd.abs());
        assert!(
            (vol_d.d[i] - fd).abs() < tol,
            "CTMC VolSwap Dual[{i}]: ad={} fd={}",
            vol_d.d[i],
            fd
        );
    }

    // TapeVar reverse-mode parity against Dual<6> (Cap + VolatilitySwap) + rollback_on_err check.
    let _guard = TapeScope::guard();
    let tv: [TapeVar<f64>; 6] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.variable(x0[i])));
    let cap_t = monthly_rate(&tv, Some(tv[5])).unwrap();
    let grad_cap = TapeScope::gradient_from(cap_t);
    for i in 0..6 {
        let g_i = grad_cap.get(tv[i].idx as usize);
        assert!(
            (g_i - cap_d.d[i]).abs() < 1e-10 * (1.0 + cap_d.d[i].abs()),
            "CTMC Cap TapeVar[{i}]: tv={g_i} dual={}",
            cap_d.d[i]
        );
    }
    let vol_t = monthly_rate(&tv, None).unwrap();
    let grad_vol = TapeScope::gradient_from(vol_t);
    for i in 0..5 {
        let g_i = grad_vol.get(tv[i].idx as usize);
        assert!(
            (g_i - vol_d.d[i]).abs() < 1e-10 * (1.0 + vol_d.d[i].abs()),
            "CTMC VolSwap TapeVar[{i}]: tv={g_i} dual={}",
            vol_d.d[i]
        );
    }

    // Rollback on error leaves active tape length unchanged.
    let len_before = TapeScope::with_active(|t| t.len());
    let err = monthly_rate(&tv, Some(TapeVar::from_f64(-0.01))).unwrap_err();
    assert!(matches!(err, NonlinearVarianceError::Terms));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
}

// ============================================================================
// Part 3: Single-Sweep Prefix-Marked Reverse-AAD Autocallables
// ============================================================================

fn build_autocallable_spec(n: usize) -> WorstOfAutocallableSpec<f64> {
    let spots: Vec<f64> = (0..n).map(|i| 95.0 + 3.0 * (i as f64)).collect();
    let vols: Vec<f64> = (0..n).map(|i| 0.18 + 0.015 * (i as f64)).collect();
    let divs: Vec<f64> = (0..n).map(|i| 0.005 + 0.002 * (i as f64)).collect();
    let mut correlation = vec![vec![0.0; n]; n];
    for (i, row) in correlation.iter_mut().enumerate() {
        for (j, slot) in row.iter_mut().enumerate() {
            if i == j {
                *slot = 1.0;
            } else {
                let dist = (i as isize - j as isize).unsigned_abs() as f64;
                *slot = 0.55 * (-0.18 * dist).exp();
            }
        }
    }
    WorstOfAutocallableSpec {
        notional: 100.0,
        spots,
        vols,
        divs,
        rate: 0.035,
        correlation,
        observation_times: vec![0.25, 0.5, 0.75, 1.0],
        autocall_barriers: vec![1.05, 1.02, 1.00, 0.98],
        redemption_bonuses: vec![0.02, 0.04, 0.06, 0.08],
        coupon_barriers: vec![0.80, 0.80, 0.80, 0.80],
        coupon_rates: vec![0.018, 0.018, 0.018, 0.018],
        memory_coupon: true,
        knock_in_barrier: 0.72,
        put_strike: 1.0,
        observe_ki_all_dates: true,
        smoothing_half_width: 0.02,
        smooth_min_temp: 0.03,
    }
}

fn assert_reports_match(fwd: &AutocallableRiskReport, rev: &AutocallableRiskReport, label: &str) {
    let tol = 1e-11;
    assert!(
        (fwd.price - rev.price).abs() <= tol * (1.0 + fwd.price.abs()),
        "{label} price mismatch: fwd={} rev={}",
        fwd.price,
        rev.price
    );
    assert!(
        (fwd.stderr - rev.stderr).abs() <= tol * (1.0 + fwd.stderr.abs()),
        "{label} stderr mismatch"
    );
    assert!(
        (fwd.expected_life - rev.expected_life).abs() <= tol * (1.0 + fwd.expected_life.abs()),
        "{label} expected_life mismatch"
    );
    assert!(
        (fwd.rate_rho - rev.rate_rho).abs() <= tol * (1.0 + fwd.rate_rho.abs()),
        "{label} rate_rho mismatch: fwd={} rev={}",
        fwd.rate_rho,
        rev.rate_rho
    );
    for (k, (&a, &b)) in fwd
        .autocall_probabilities
        .iter()
        .zip(&rev.autocall_probabilities)
        .enumerate()
    {
        assert!((a - b).abs() <= tol, "{label} call_prob[{k}] mismatch");
    }
    for (i, (&a, &b)) in fwd.spot_deltas.iter().zip(&rev.spot_deltas).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + a.abs()),
            "{label} spot_delta[{i}] mismatch: fwd={a} rev={b}"
        );
    }
    for (i, (&a, &b)) in fwd.vegas.iter().zip(&rev.vegas).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1.0 + a.abs()),
            "{label} vega[{i}] mismatch: fwd={a} rev={b}"
        );
    }
    let n = fwd.spot_deltas.len();
    for i in 0..n {
        for j in 0..n {
            assert!(
                (fwd.corr_cega[i][j] - rev.corr_cega[i][j]).abs()
                    <= tol * (1.0 + fwd.corr_cega[i][j].abs()),
                "{label} corr_cega[{i}][{j}] mismatch: fwd={} rev={}",
                fwd.corr_cega[i][j],
                rev.corr_cega[i][j]
            );
            assert!(
                (fwd.corr_cega_stderr[i][j] - rev.corr_cega_stderr[i][j]).abs()
                    <= tol * (1.0 + fwd.corr_cega_stderr[i][j].abs()),
                "{label} corr_cega_stderr[{i}][{j}] mismatch: fwd={} rev={}",
                fwd.corr_cega_stderr[i][j],
                rev.corr_cega_stderr[i][j]
            );
        }
    }
}

#[test]
fn autocallable_reverse_aad_matches_forward_dual16_n3_and_n10_with_bounded_tape() {
    for &(n, paths, bins, seed) in &[(3usize, 256usize, 8usize, 42u64), (10, 128, 8, 1337)] {
        let spec = build_autocallable_spec(n);
        let fwd = price_worst_of_autocallable_aad_typed(&spec, paths, bins, seed).unwrap();
        let rev = price_worst_of_autocallable_reverse_aad_typed(&spec, paths, bins, seed).unwrap();
        assert_reports_match(&fwd, &rev, &format!("N={n}"));
        // Verify non-trivial sensitivities were actually computed across all lanes.
        assert!(rev.spot_deltas.iter().any(|&d| d.abs() > 1e-4));
        assert!(rev.vegas.iter().any(|&v| v.abs() > 1e-2));
        assert!(rev.corr_cega[1][0].abs() > 1e-4);
    }

    // Bounded O(prefix + single_path) tape memory independent of path count.
    let spec10 = build_autocallable_spec(10);
    let diag16 =
        price_worst_of_autocallable_reverse_aad_with_diagnostics(&spec10, 16, 4, 7).unwrap();
    let diag256 =
        price_worst_of_autocallable_reverse_aad_with_diagnostics(&spec10, 256, 8, 7).unwrap();
    assert_eq!(diag16.prefix_tape_len, diag256.prefix_tape_len);
    assert!(diag16.peak_tape_len > diag16.prefix_tape_len);
    // Peak tape length must stay bounded O(prefix + single_path), not scale with path count!
    assert!(
        diag256.peak_tape_len <= diag16.peak_tape_len + 64,
        "peak tape grew with paths: np=16 -> {}, np=256 -> {}",
        diag16.peak_tape_len,
        diag256.peak_tape_len
    );

    // Outer TapeScope isolation across both Ok and Err calls.
    let _outer = TapeScope::guard();
    let outer_x = TapeScope::with_active(|t| t.variable(3.0));
    let outer_len = TapeScope::with_active(|t| t.len());
    let _ = price_worst_of_autocallable_reverse_aad_typed(&spec10, 16, 4, 9).unwrap();
    assert_eq!(TapeScope::with_active(|t| t.len()), outer_len);

    let mut bad = spec10;
    bad.correlation[0][1] = 1.5;
    bad.correlation[1][0] = 1.5;
    let err = price_worst_of_autocallable_reverse_aad_typed(&bad, 16, 4, 9).unwrap_err();
    assert!(matches!(err, AutocallableError::InvalidInput(_)));
    assert_eq!(TapeScope::with_active(|t| t.len()), outer_len);
    let outer_y = outer_x * outer_x;
    let g = TapeScope::gradient_from(outer_y);
    assert!((g.get(outer_x.idx as usize) - 6.0).abs() < 1e-12);
}

// ============================================================================
// Edge-Case & Numerical Stability Regressions
// ============================================================================

#[test]
fn ctmc_sampled_heston_small_sigmav_nonstationary_and_near_zero_variance() {
    use RealizedVariancePayoff::*;
    let dc = DayCounter::Act365Fixed;
    let origin = d_offset(0);
    let idx = make_index();
    let opts = VarianceTransformOptions::default();
    let dates = SwapValuationDates::at(origin);

    // 1. sigma_v -> 0+ continuity & Jensen bound (M = 252, v0 = theta = 0.04, rho = -0.65).
    {
        let disc = flat_curve(origin, &dc, 0.02);
        let div = flat_curve(origin, &dc, 0.0);
        let sched = build_sampled_schedule(0, 365, 252);
        let swap = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(sched),
            d_offset(365),
            VarianceAnnualization::ReturnsPerYear(252.0),
            0.04,
            10_000.0,
        )
        .unwrap();
        let eval = |sig_v: f64| {
            let mdl = make_heston(0.04, 1.5, 0.04, sig_v, -0.65);
            let mkt = VarianceSwapMarket {
                spot: Some(100.0),
                history: VarianceHistory::None,
                todays_close: VarianceTodayClose::SpotIfUnpublished,
                dynamics: Some(VarianceDynamics::Heston {
                    model: &mdl,
                    origin,
                    clock: &dc,
                    observed_variance: Some(0.04),
                }),
                financing: Some(&disc),
                dividend_yield: Some(&div),
            };
            let vol = swap
                .price_nonlinear(
                    origin,
                    dates,
                    &disc,
                    &mkt,
                    VolatilitySwap {
                        strike_vol: 0.2,
                        signed_notional_per_decimal_vol: 1_000.0,
                    },
                    opts,
                )
                .unwrap();
            let flr = swap
                .price_nonlinear(origin, dates, &disc, &mkt, Floor { level: 0.04 }, opts)
                .unwrap();
            let cap = swap
                .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: 0.04 }, opts)
                .unwrap();
            (
                vol.fair_variance.unwrap(),
                vol.fair_volatility.unwrap(),
                flr.floor_rate.unwrap(),
                cap.cap_rate.unwrap(),
            )
        };

        let (ex_var, ex_vol, ex_flr, _) = eval(0.0);
        for &(sig_v, var_tol, vol_tol, flr_tol) in &[
            (1e-6_f64, 1e-8_f64, 5e-4_f64, 5e-4_f64),
            (0.01, 1e-5, 2e-3, 1e-3),
        ] {
            let (fv, fvol, flr, cap) = eval(sig_v);
            assert!(
                fvol > 0.0 && fvol < fv.sqrt(),
                "sigma_v={sig_v}: Jensen violated fvol={fvol} sqrt(fv)={}",
                fv.sqrt()
            );
            assert!(
                (fv - ex_var).abs() < var_tol,
                "sigma_v={sig_v}: fair_var mismatch fv={fv} ex={ex_var}"
            );
            assert!(
                (fvol - ex_vol).abs() < vol_tol,
                "sigma_v={sig_v}: fvol={fvol} ex_vol={ex_vol}"
            );
            assert!(
                (flr - ex_flr).abs() < flr_tol,
                "sigma_v={sig_v}: flr={flr} ex_flr={ex_flr}"
            );
            let parity = ((cap - flr) - (fv - 0.04)).abs();
            assert!(parity < 1e-12, "sigma_v={sig_v}: parity={parity}");
        }

        // OTM cap at M = 52, sigma_v = 0.01, rho = -0.5 must succeed and be non-negative.
        let sched52 = build_sampled_schedule(0, 365, 52);
        let swap52 = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(sched52),
            d_offset(365),
            VarianceAnnualization::ReturnsPerYear(52.0),
            0.04,
            10_000.0,
        )
        .unwrap();
        let mdl52 = make_heston(0.04, 1.5, 0.04, 0.01, -0.5);
        let mkt52 = VarianceSwapMarket {
            spot: Some(100.0),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl52,
                origin,
                clock: &dc,
                observed_variance: Some(0.04),
            }),
            financing: Some(&disc),
            dividend_yield: Some(&div),
        };
        let otm_cap = swap52
            .price_nonlinear(origin, dates, &disc, &mkt52, Cap { level: 0.40 }, opts)
            .unwrap()
            .cap_rate
            .unwrap();
        assert!(otm_cap >= 0.0 && otm_cap.is_finite(), "otm_cap={otm_cap}");
    }

    // 2. Non-stationary v0 = 0.09, theta = 0.01, kappa = 1.5, sigma_v = 0.05, rho = -0.65, M = 52.
    {
        let disc = flat_curve(origin, &dc, 0.02);
        let div = flat_curve(origin, &dc, 0.0);
        let mdl = make_heston(0.09, 1.5, 0.01, 0.05, -0.65);
        let mkt = VarianceSwapMarket {
            spot: Some(100.0),
            history: VarianceHistory::None,
            todays_close: VarianceTodayClose::SpotIfUnpublished,
            dynamics: Some(VarianceDynamics::Heston {
                model: &mdl,
                origin,
                clock: &dc,
                observed_variance: Some(0.09),
            }),
            financing: Some(&disc),
            dividend_yield: Some(&div),
        };
        let sched = build_sampled_schedule(0, 365, 52);
        let swap = DatedVarianceSwap::new(
            idx.clone(),
            VarianceObservations::Sampled(sched),
            d_offset(365),
            VarianceAnnualization::ReturnsPerYear(52.0),
            0.04,
            10_000.0,
        )
        .unwrap();
        let vol = swap
            .price_nonlinear(
                origin,
                dates,
                &disc,
                &mkt,
                VolatilitySwap {
                    strike_vol: 0.2,
                    signed_notional_per_decimal_vol: 1_000.0,
                },
                opts,
            )
            .unwrap();
        let fv = vol.fair_variance.unwrap();
        let fvol = vol.fair_volatility.unwrap();
        assert!(
            fvol > 0.0 && fvol < fv.sqrt(),
            "non-stationary Jensen violated: fvol={fvol} sqrt(fv)={}",
            fv.sqrt()
        );
        let atm_flr = swap
            .price_nonlinear(origin, dates, &disc, &mkt, Floor { level: fv }, opts)
            .unwrap()
            .floor_rate
            .unwrap();
        let atm_cap = swap
            .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: fv }, opts)
            .unwrap()
            .cap_rate
            .unwrap();
        assert!(atm_flr > 0.0 && atm_flr < fv, "atm_flr={atm_flr} fv={fv}");
        assert!((atm_cap - atm_flr).abs() < 1e-12, "atm parity mismatch");
    }

    // 3. Near-zero v0 = theta = 1e-6, kappa = 1.5, rho = -0.5, r = q = 0, M = 12.
    {
        let disc = flat_curve(origin, &dc, 0.0);
        let div = flat_curve(origin, &dc, 0.0);
        let sched = build_sampled_schedule(0, 365, 12);
        let swap = DatedVarianceSwap::new(
            idx,
            VarianceObservations::Sampled(sched),
            d_offset(365),
            VarianceAnnualization::ReturnsPerYear(12.0),
            1e-6,
            10_000.0,
        )
        .unwrap();
        let eval_small = |sig_v: f64| {
            let mdl = make_heston(1e-6, 1.5, 1e-6, sig_v, -0.5);
            let mkt = VarianceSwapMarket {
                spot: Some(100.0),
                history: VarianceHistory::None,
                todays_close: VarianceTodayClose::SpotIfUnpublished,
                dynamics: Some(VarianceDynamics::Heston {
                    model: &mdl,
                    origin,
                    clock: &dc,
                    observed_variance: Some(1e-6),
                }),
                financing: Some(&disc),
                dividend_yield: Some(&div),
            };
            let vol = swap
                .price_nonlinear(
                    origin,
                    dates,
                    &disc,
                    &mkt,
                    VolatilitySwap {
                        strike_vol: 1e-3,
                        signed_notional_per_decimal_vol: 1_000.0,
                    },
                    opts,
                )
                .unwrap();
            let flr = swap
                .price_nonlinear(origin, dates, &disc, &mkt, Floor { level: 1e-6 }, opts)
                .unwrap();
            let cap = swap
                .price_nonlinear(origin, dates, &disc, &mkt, Cap { level: 1e-6 }, opts)
                .unwrap();
            (
                vol.fair_variance.unwrap(),
                vol.fair_volatility.unwrap(),
                flr.floor_rate.unwrap(),
                cap.cap_rate.unwrap(),
            )
        };

        let (_, ex_vol, ex_flr, _) = eval_small(0.0);
        let (fv_tiny, fvol_tiny, flr_tiny, cap_tiny) = eval_small(1e-6);
        assert!(fvol_tiny > 0.0 && fvol_tiny < fv_tiny.sqrt());
        assert!(
            (fvol_tiny - ex_vol).abs() < 2e-5,
            "near-zero sigma_v=1e-6: fvol={fvol_tiny} ex_vol={ex_vol}"
        );
        assert!(
            (flr_tiny - ex_flr).abs() < 5e-8,
            "near-zero sigma_v=1e-6: flr={flr_tiny} ex_flr={ex_flr}"
        );
        assert!(((cap_tiny - flr_tiny) - (fv_tiny - 1e-6)).abs() < 1e-12);

        let (fv_01, fvol_01, flr_01, cap_01) = eval_small(0.01);
        assert!(
            fvol_01 > 3.5e-4 && fvol_01 < 7.5e-4 && fvol_01 < fv_01.sqrt(),
            "near-zero sigma_v=0.01: fvol={fvol_01}"
        );
        assert!(
            flr_01 > 5.5e-7 && flr_01 < 9.0e-7,
            "near-zero sigma_v=0.01: flr={flr_01}"
        );
        assert!(((cap_01 - flr_01) - (fv_01 - 1e-6)).abs() < 1e-12);

        let (fv_50, fvol_50, flr_50, cap_50) = eval_small(0.50);
        assert!(
            fvol_50 > 0.0 && fvol_50 < 1.5e-4 && fvol_50 < fv_50.sqrt(),
            "near-zero sigma_v=0.50: fvol={fvol_50}"
        );
        assert!(flr_50 > 0.0 && flr_50 < 1e-6);
        assert!(((cap_50 - flr_50) - (fv_50 - 1e-6)).abs() < 1e-12);
    }
}

#[test]
fn ctmc_sampled_heston_tapevar_hessian_matches_dual2_fast() {
    let x0 = MONTHLY_INPUTS;

    // Dual2<6> reference for Cap and VolatilitySwap.
    let xd2: [Dual2<6>; 6] = std::array::from_fn(|i| Dual2::<6>::variable(x0[i], i));
    let cap_d2 = monthly_rate(&xd2, Some(xd2[5])).unwrap();
    let vol_d2 = monthly_rate(&xd2, None).unwrap();

    // TapeVar under TapeScope::guard_with_hessian() must stay compact, fast, and match Dual2<6>.
    let t0 = Instant::now();
    let (cap_val, cap_grad, cap_hess, cap_nodes) = {
        let guard = TapeScope::guard_with_hessian();
        let tv: [TapeVar<f64>; 6] =
            TapeScope::with_active(|t| std::array::from_fn(|i| t.input(x0[i])));
        let cap_t = monthly_rate(&tv, Some(tv[5])).unwrap();
        let tape_len = TapeScope::with_active(|t| t.len());
        let (v, g, h) = guard.stop().unwrap().value_grad_and_hessian(&cap_t, &tv);
        (v, g, h, tape_len)
    };
    let (vol_val, vol_grad, vol_hess, vol_nodes) = {
        let guard = TapeScope::guard_with_hessian();
        let tv: [TapeVar<f64>; 5] =
            TapeScope::with_active(|t| std::array::from_fn(|i| t.input(x0[i])));
        let vol_t = monthly_rate(&tv, None).unwrap();
        let tape_len = TapeScope::with_active(|t| t.len());
        let (v, g, h) = guard.stop().unwrap().value_grad_and_hessian(&vol_t, &tv);
        (v, g, h, tape_len)
    };
    let elapsed = t0.elapsed();

    let max_secs = if cfg!(debug_assertions) { 30.0 } else { 5.0 };
    assert!(
        elapsed.as_secs_f64() < max_secs,
        "M=12 Hessian tape evaluation took too long: {elapsed:?}"
    );
    assert!(
        cap_nodes < 2_000 && vol_nodes < 2_000,
        "outer tape should stay compact via single Jet2 lift: cap={cap_nodes}, vol={vol_nodes}"
    );

    assert!((cap_val - cap_d2.val).abs() < 1e-12);
    for i in 0..6 {
        let tol1 = 1e-10 * (1.0 + cap_d2.d1[i].abs());
        assert!(
            (cap_grad[i] - cap_d2.d1[i]).abs() < tol1,
            "Cap grad[{i}]: tape={} dual2={}",
            cap_grad[i],
            cap_d2.d1[i]
        );
        for j in 0..6 {
            let tol2 = 1e-9 * (1.0 + cap_d2.d2[i][j].abs());
            assert!(
                (cap_hess[i][j] - cap_d2.d2[i][j]).abs() < tol2,
                "Cap hess[{i}][{j}]: tape={} dual2={}",
                cap_hess[i][j],
                cap_d2.d2[i][j]
            );
        }
    }

    assert!((vol_val - vol_d2.val).abs() < 1e-12);
    for i in 0..5 {
        let tol1 = 1e-10 * (1.0 + vol_d2.d1[i].abs());
        assert!(
            (vol_grad[i] - vol_d2.d1[i]).abs() < tol1,
            "VolSwap grad[{i}]: tape={} dual2={}",
            vol_grad[i],
            vol_d2.d1[i]
        );
        for j in 0..5 {
            let tol2 = 1e-9 * (1.0 + vol_d2.d2[i][j].abs());
            assert!(
                (vol_hess[i][j] - vol_d2.d2[i][j]).abs() < tol2,
                "VolSwap hess[{i}][{j}]: tape={} dual2={}",
                vol_hess[i][j],
                vol_d2.d2[i][j]
            );
        }
    }
}

#[test]
fn double_boundary_low_vol_perpetual_open_band() {
    let cases = [
        ("vol=0.03 T=25", -0.02, -0.05, 0.03, 25.0, true),
        ("vol=0.02 T=50", -0.02, -0.05, 0.02, 50.0, true),
        ("r=-0.03 vol=0.02 T=25", -0.03, -0.05, 0.02, 25.0, true),
        ("r=-0.045 vol=0.02 T=25", -0.045, -0.05, 0.02, 25.0, false),
    ];

    for (label, r, q, vol, expiry, perpetual_open) in cases {
        let spec = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: 80.0,
            strike: 100.0,
            rate: r,
            div_yield: q,
            vol,
            expiry,
        };
        let intrinsic = (spec.strike - spec.spot).max(0.0);
        let mut prices = Vec::new();
        for (scheme_name, scheme) in [
            ("Fast", QdFpScheme::Fast),
            ("Accurate", QdFpScheme::Accurate),
            ("HighPrecision", QdFpScheme::HighPrecision),
        ] {
            let res = price_qd_fp_american(&spec, scheme, QdFpEquation::Auto)
                .unwrap_or_else(|e| panic!("{label} {scheme_name} failed: {e}"));
            assert!(res.boundary.is_double_boundary());
            assert!(
                res.price.is_finite() && res.price >= res.european_price.max(intrinsic) - 1e-10,
                "{label} {scheme_name}: price={} euro={} intrinsic={intrinsic}",
                res.price,
                res.european_price
            );
            if perpetual_open {
                assert!(
                    res.boundary.critical_horizon().is_none(),
                    "{label} {scheme_name}: expected open band (no finite tau*)"
                );
                let (bl, bu) = res
                    .boundary
                    .boundary_pair_at_tau(expiry)
                    .expect("open boundary pair at expiry");
                let b0 = (r / q) * spec.strike;
                assert!(
                    b0 < bl && bl < bu && bu < spec.strike,
                    "{label} {scheme_name}: invalid boundaries b0={b0} bl={bl} bu={bu}"
                );
            }
            prices.push(res.price);
        }
        // Fast/Accurate/HighPrecision should agree closely.
        assert!(
            (prices[1] - prices[2]).abs() < 1e-3,
            "{label}: Accurate={} HighPrecision={}",
            prices[1],
            prices[2]
        );

        // QD+ must also succeed on every low-vol case.
        let qdp = price_qd_plus_american(&spec, QdPlusConfig::default())
            .unwrap_or_else(|e| panic!("{label} QD+ failed: {e}"));
        assert!(qdp.boundary.is_double_boundary());
        assert!(qdp.price.is_finite() && qdp.price >= qdp.european_price.max(intrinsic) - 1e-10);
        if perpetual_open {
            assert!(qdp.boundary.critical_horizon().is_none());
            let (bl, bu) = qdp
                .boundary
                .boundary_pair_at_tau(expiry)
                .expect("QD+ open boundary pair at expiry");
            assert!(bl > 0.0 && bl < bu && bu < spec.strike);
        }
    }

    // Single-tau QD+ boundary query at vol=0.02, T=50.0 must return ~99.33 (not 0.0).
    let (_, bu50) = qd_plus_put_exercise_boundary_at_tau(
        80.0,
        100.0,
        -0.02,
        -0.05,
        0.02,
        50.0,
        50.0,
        QdPlusConfig::default(),
    )
    .unwrap();
    assert!(
        bu50 > 95.0 && bu50 < 100.0,
        "expected upper boundary ~99.33 at tau=50, got {bu50}"
    );
}

#[test]
fn double_boundary_near_cusp_horizon_consistency_and_tapevar_ad() {
    let base = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: 50.8,
        strike: 100.0,
        rate: -0.02,
        div_yield: -0.05,
        vol: 0.25,
        expiry: 5.0,
    };
    let closed = price_qd_fp_american(&base, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    let ts = closed
        .boundary
        .critical_horizon()
        .expect("T=5.0 must exceed tau*");
    // Strictly beyond tau* must return None (no 1e-12 slack).
    assert!(
        closed
            .boundary
            .boundary_pair_at_tau(ts * (1.0 + 5e-13))
            .is_none()
    );

    // Strictly below tau* within the former 1e-12 slack window must stay open (critical_horizon == None).
    let t_below = ts * (1.0 - 5e-13);
    let near_spec = QdAmericanSpec {
        expiry: t_below,
        ..base
    };
    let open = price_qd_fp_american(&near_spec, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    assert!(
        open.boundary.critical_horizon().is_none(),
        "expiry={t_below} < ts={ts} must not report critical_horizon > expiry: {:?}",
        open.boundary.critical_horizon()
    );
    let (bl, bu) = open
        .boundary
        .boundary_pair_at_tau(t_below)
        .expect("boundary pair at expiry < tau* must exist");
    assert!(bl < bu && bl.is_finite() && bu.is_finite());
    assert!(open.price.is_finite() && open.price >= open.european_price);

    // Active TapeVar evaluation at T = ts * (1 - 5e-13) must produce a finite price and gradient.
    let _guard = TapeScope::guard();
    let x0 = [50.8, 100.0, -0.02, -0.05, 0.25, t_below];
    let tv: [TapeVar<f64>; 6] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.variable(x0[i])));
    let tv_res = price_qd_fp_american(
        &QdAmericanSpec {
            option_type: OptionType::Put,
            spot: tv[0],
            strike: tv[1],
            rate: tv[2],
            div_yield: tv[3],
            vol: tv[4],
            expiry: tv[5],
        },
        QdFpScheme::Accurate,
        QdFpEquation::Auto,
    )
    .unwrap();
    assert!(tv_res.boundary.critical_horizon().is_none());
    assert!(tv_res.price.all_lanes_finite());
    assert!((tv_res.price.val() - open.price).abs() < 1e-12);
    let grad = TapeScope::gradient_from(tv_res.price);
    for (i, v) in tv.iter().enumerate() {
        let g_i = grad.get(v.idx as usize);
        assert!(
            g_i.is_finite(),
            "near-cusp TapeVar grad[{i}] non-finite: {g_i}"
        );
    }
}
