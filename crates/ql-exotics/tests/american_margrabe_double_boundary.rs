//! Tests for double-boundary American Margrabe exchange options ($q_2 < q_1 < 0$)
//! routed through `qd_american/double_boundary.rs`:
//! 1. High-resolution PDE (BDF2 PDAS LCP Richardson) & 1D CRR binomial cross-validation
//!    across open-horizon ($T < \tau^*$), closed-horizon ($T > \tau^*$), deeply closed
//!    ($T \gg \tau^*$), and perpetual-open-band regimes.
//! 2. Critical intersection $\tau^*$ cusp regime & dimensionless boundary curve invariants.
//! 3. Exact 1-homogeneity, quantity scaling invariance, and 1st/2nd-order Euler identities.
//! 4. Put-call exchange symmetry, bounds ($V \ge \max(V_{\text{Euro}}, \text{intrinsic})$),
//!    and `AmericanMargrabeModel` variants (`QuantLibBjerksundStensland`, `BjerksundStensland2002`,
//!    `QdFp`, `QdPlus`).
//! 5. Zero-variance deterministic limit ($\rho = \pm 1, \sigma_1 = \sigma_2$, $\sigma_1 = \sigma_2 = 0$,
//!    $T = 0$) with interior exercise maximum $t^*$ and zero `0/0` NaN AD lanes.
//! 6. `Dual`, `Dual2`, and `TapeVar` coupled double-boundary IFT sensitivities vs central FD
//!    plus `TapeScope::rollback_on_err` tape cleanliness.

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_exotics::{
    AmericanMargrabeDoubleBoundaryReport, AmericanMargrabeModel, AmericanMargrabeSpec, OptionType,
    PartialLookbackMargrabeError, QdAmericanSpec, QdFpEquation, QdFpScheme, QdPlusConfig,
    price_american_margrabe, price_american_margrabe_double_boundary_report,
    price_american_margrabe_double_boundary_report_qd_plus,
    price_american_margrabe_double_boundary_report_with_scheme, price_american_margrabe_with_model,
    price_qd_fp_american, price_qd_plus_american,
};
use ql_vol::black_scholes_price;

/// Solves tridiagonal system `a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = rhs[i]` via Thomas algorithm.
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

/// Graded-mesh BDF2 Primal-Dual Active Set (Howard) LCP PDE solver for the unit-strike
/// dual American put $P(z, 1; r=q_1, q=q_2, \sigma_M, T)$ in log-spot $x = \ln z$.
#[allow(clippy::too_many_arguments)]
fn solve_dual_put_lcp_pde(
    ratios: &[f64],
    q1: f64,
    q2: f64,
    vol: f64,
    expiry: f64,
    nx_half: usize,
    nt: usize,
) -> Vec<f64> {
    let n = 2 * nx_half + 1;
    let x_max = (6.0 * vol * expiry.sqrt()).max(3.5);
    let dx = x_max / (nx_half as f64);
    let xs: Vec<f64> = (0..n).map(|i| -x_max + (i as f64) * dx).collect();
    let z_grid: Vec<f64> = xs.iter().map(|&x| x.exp()).collect();
    let payoff: Vec<f64> = z_grid.iter().map(|&z| (1.0 - z).max(0.0)).collect();

    let sig2 = vol * vol;
    let mu = q1 - q2 - 0.5 * sig2;
    let alpha = 0.5 * sig2 / (dx * dx) - 0.5 * mu / dx;
    let gamma = 0.5 * sig2 / (dx * dx) + 0.5 * mu / dx;
    let beta = sig2 / (dx * dx) + q1;
    assert!(alpha > 0.0 && gamma > 0.0, "PDE grid violates M-matrix CFL");

    let mut v = payoff.clone();
    {
        let xm = -0.5 * dx;
        let xp = 0.0;
        v[nx_half] = ((xp - xm) - (xp.exp() - xm.exp())) / dx;
    }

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
        let bc_low = ((-q1 * tau).exp() - z_grid[0] * (-q2 * tau).exp()).max(payoff[0]);
        let bc_high = 0.0;
        let m_l = -factor * alpha;
        let m_d = 1.0 + factor * beta;
        let m_u = -factor * gamma;
        for _ in 0..40 {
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

    let mut v_prev = v.clone();
    step_implicit(&v, taus[1], taus[1], &mut v_next);
    v.copy_from_slice(&v_next);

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

    ratios
        .iter()
        .map(|&z| {
            let x = z.ln();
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

/// Richardson-extrapolated PDE reference for American Margrabe $V(S, X; q_1, q_2, \sigma_M, T)$.
fn american_margrabe_pde_richardson(
    pairs: &[(f64, f64)],
    q1: f64,
    q2: f64,
    vol: f64,
    expiry: f64,
) -> Vec<f64> {
    let ratios: Vec<f64> = pairs.iter().map(|&(s, x)| x / s).collect();
    let coarse = solve_dual_put_lcp_pde(&ratios, q1, q2, vol, expiry, 400, 300);
    let fine = solve_dual_put_lcp_pde(&ratios, q1, q2, vol, expiry, 800, 600);
    pairs
        .iter()
        .zip(coarse.iter().zip(&fine))
        .map(|(&(s, _), (&c, &f))| s * ((4.0 * f - c) / 3.0))
        .collect()
}

/// 1D CRR binomial reference in the asset-2 numeraire ($r_{\text{eff}} = q_2, q_{\text{eff}} = q_1$).
fn american_margrabe_crr_binomial(
    s: f64,
    x: f64,
    q1: f64,
    q2: f64,
    vol: f64,
    expiry: f64,
    steps: usize,
) -> f64 {
    let dt = expiry / (steps as f64);
    let u = (vol * dt.sqrt()).exp();
    let d = 1.0 / u;
    let growth = ((q2 - q1) * dt).exp();
    let p = (growth - d) / (u - d);
    assert!(
        p > 0.0 && p < 1.0,
        "CRR risk-neutral probability out of (0, 1): {p}"
    );
    let disc = (-q2 * dt).exp();

    let mut v: Vec<f64> = (0..=steps)
        .map(|j| {
            let st = s * u.powi(j as i32) * d.powi((steps - j) as i32);
            (st - x).max(0.0)
        })
        .collect();

    for i in (0..steps).rev() {
        for j in 0..=i {
            let hold = disc * (p * v[j + 1] + (1.0 - p) * v[j]);
            let st = s * u.powi(j as i32) * d.powi((i - j) as i32);
            v[j] = hold.max(st - x);
        }
    }
    v[0]
}

fn composite_vol_f64(v1: f64, v2: f64, rho: f64) -> f64 {
    if rho >= 0.0 {
        let diff = v1 - v2;
        (diff * diff + 2.0 * (1.0 - rho) * v1 * v2).max(0.0).sqrt()
    } else {
        let sum = v1 + v2;
        (sum * sum - 2.0 * (1.0 + rho) * v1 * v2).max(0.0).sqrt()
    }
}

#[test]
fn double_boundary_margrabe_matches_pde_and_binomial_all_regimes() {
    // Case A: Open horizon T = 1.0 < tau* (~2.795), q2 = -0.05 < q1 = -0.02 < 0,
    // v1 = 0.20, v2 = 0.15, rho = 0.0 => sigma_M = 0.25.
    // Exchange ratio exercise band at T=1 is roughly [1.516, 2.147].
    // Test OTM (0.85), ATM (1.0), below b_l (1.30), inside band (1.80), and above b_u (2.80).
    let q1 = -0.02;
    let q2 = -0.05;
    let v1 = 0.20;
    let v2 = 0.15;
    let rho = 0.0;
    let sigma_m = composite_vol_f64(v1, v2, rho);
    assert!((sigma_m - 0.25).abs() < 1e-15);

    let pairs_a = [
        (85.0, 100.0),  // OTM
        (100.0, 100.0), // ATM
        (130.0, 100.0), // ITM below lower boundary b_l(1)
        (180.0, 100.0), // Strictly inside exercise band [b_l(1), b_u(1)] -> exact intrinsic
        (280.0, 100.0), // Deep ITM above upper boundary b_u(1) -> wait is optimal!
    ];
    let pde_a = american_margrabe_pde_richardson(&pairs_a, q1, q2, sigma_m, 1.0);
    for (&(s, x), &pde_v) in pairs_a.iter().zip(&pde_a) {
        let spec = AmericanMargrabeSpec {
            spot1: s,
            spot2: x,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: q1,
            div_yield2: q2,
            rate: 0.04,
            vol1: v1,
            vol2: v2,
            correlation: rho,
            expiry: 1.0,
        };
        let price_default = price_american_margrabe(&spec).unwrap();
        let price_bs2002 = price_american_margrabe_with_model(
            &spec,
            AmericanMargrabeModel::BjerksundStensland2002,
        )
        .unwrap();
        let price_qdfp =
            price_american_margrabe_with_model(&spec, AmericanMargrabeModel::QdFp).unwrap();
        let price_qdplus =
            price_american_margrabe_with_model(&spec, AmericanMargrabeModel::QdPlus).unwrap();
        let report = price_american_margrabe_double_boundary_report(&spec).unwrap();

        assert!((price_default - report.price).abs() < 1e-14);
        assert!((price_bs2002 - report.price).abs() < 1e-14);
        assert!((price_qdfp - report.price).abs() < 1e-14);
        assert!(report.critical_horizon.is_none());
        let (bl_t, bu_t) = report.ratio_boundary_pair_at_tau(1.0).unwrap();
        assert!(1.0 < bl_t && bl_t < bu_t && bu_t < q2 / q1);

        // Matches high-res Richardson PDE within 3e-5 and CRR(2500) binomial within 5e-3.
        assert!(
            (report.price - pde_v).abs() < 3e-5 * (1.0 + s / 100.0),
            "Case A S={s}, X={x}: qd_fp={} pde={} diff={:.3e}",
            report.price,
            pde_v,
            (report.price - pde_v).abs()
        );
        let binom_v = american_margrabe_crr_binomial(s, x, q1, q2, sigma_m, 1.0, 2500);
        assert!(
            (report.price - binom_v).abs() < 5e-3 * (1.0 + s / 100.0),
            "Case A S={s}, X={x}: qd_fp={} binom={} diff={:.3e}",
            report.price,
            binom_v,
            (report.price - binom_v).abs()
        );
        assert!(
            (price_qdplus - pde_v).abs() < 5e-2 * (1.0 + s / 100.0),
            "Case A QD+ S={s}: qd+={price_qdplus} pde={pde_v}"
        );

        let euro_ref = black_scholes_price(s, x, sigma_m, 1.0, q2, q1, true).max(0.0);
        assert!((report.european_price - euro_ref).abs() < 1e-12);
        let intrinsic = (s - x).max(0.0);
        assert!(report.price + 1e-14 >= report.european_price.max(intrinsic));
        assert!(
            (report.early_exercise_premium - (report.price - report.european_price).max(0.0)).abs()
                < 1e-13
        );

        // Ratio Y = 1.80 is strictly inside [b_l(1), b_u(1)] => immediate exercise is optimal.
        if (s - 180.0).abs() < 1e-12 {
            assert!(1.80 > bl_t && 1.80 < bu_t);
            assert!((report.price - 80.0).abs() < 1e-12);
        }
        // Ratio Y = 2.80 > b_u(1) => deep ITM continuation beats both intrinsic and European!
        if (s - 280.0).abs() < 1e-12 {
            assert!(2.80 > bu_t);
            assert!(report.price > intrinsic + 0.5);
            assert!(report.price > report.european_price + 1e-2);
        }
    }

    // Case B: Closed horizon T = 5.0 > tau* (~2.795) with non-zero correlation and non-unit quantities.
    // v1 = 0.30, v2 = 0.20, rho = 0.5625 => sigma_M = sqrt(0.09 + 0.04 - 2*0.5625*0.06) = 0.25.
    let pairs_b = [
        (90.0, 100.0),
        (150.0, 100.0),
        (195.0, 100.0),
        (300.0, 100.0),
    ];
    let pde_b = american_margrabe_pde_richardson(&pairs_b, -0.02, -0.05, 0.25, 5.0);
    for (&(s, x), &pde_v) in pairs_b.iter().zip(&pde_b) {
        let spec = AmericanMargrabeSpec {
            spot1: s / 2.5,
            spot2: x / 1.6,
            quantity1: 2.5,
            quantity2: 1.6,
            div_yield1: -0.02,
            div_yield2: -0.05,
            rate: -0.01,
            vol1: 0.30,
            vol2: 0.20,
            correlation: 0.5625,
            expiry: 5.0,
        };
        let report = price_american_margrabe_double_boundary_report(&spec).unwrap();
        let tau_star = report.critical_horizon.expect("expected finite tau* < 5.0");
        assert!((tau_star - 2.795).abs() < 2e-2, "tau*={tau_star}");
        assert!(report.ratio_boundary_pair_at_tau(4.0).is_none());
        let (bl_star, bu_star) = report.ratio_boundary_pair_at_tau(tau_star).unwrap();
        assert!((bl_star - bu_star).abs() < 1e-6);
        assert!(
            (report.price - pde_v).abs() < 5e-5 * (1.0 + s / 100.0),
            "Case B S={s}: qd_fp={} pde={} diff={:.3e}",
            report.price,
            pde_v,
            (report.price - pde_v).abs()
        );
    }

    // Case C: Deeply closed horizon T = 2.0 >> tau* (~0.194), q1 = -0.03, q2 = -0.04,
    // v1 = 0.15, v2 = 0.15, rho = 1/9 => sigma_M = 0.20.
    let pairs_c = [(95.0, 100.0), (115.0, 100.0), (150.0, 100.0)];
    let pde_c = american_margrabe_pde_richardson(&pairs_c, -0.03, -0.04, 0.20, 2.0);
    for (&(s, x), &pde_v) in pairs_c.iter().zip(&pde_c) {
        let spec = AmericanMargrabeSpec {
            spot1: s,
            spot2: x,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: -0.03,
            div_yield2: -0.04,
            rate: 0.02,
            vol1: 0.15,
            vol2: 0.15,
            correlation: 1.0 / 9.0,
            expiry: 2.0,
        };
        let report = price_american_margrabe_double_boundary_report(&spec).unwrap();
        let tau_star = report.critical_horizon.expect("expected tau* << 2.0");
        assert!((tau_star - 0.194).abs() < 5e-3, "tau*={tau_star}");
        assert!(
            (report.price - pde_v).abs() < 3e-5 * (1.0 + s / 100.0),
            "Case C S={s}: qd_fp={} pde={} diff={:.3e}",
            report.price,
            pde_v,
            (report.price - pde_v).abs()
        );
    }

    // Case D: Perpetual open band (omega - 1 = 1.5 > 0, disc = 0.25 > 0):
    // q1 = -0.01, q2 = -0.06, sigma_M = 0.20, T = 10.0 => tau* = +infinity (no collapse).
    let pairs_d = [(100.0, 100.0), (250.0, 100.0), (700.0, 100.0)];
    let pde_d = american_margrabe_pde_richardson(&pairs_d, -0.01, -0.06, 0.20, 10.0);
    for (&(s, x), &pde_v) in pairs_d.iter().zip(&pde_d) {
        let spec = AmericanMargrabeSpec {
            spot1: s,
            spot2: x,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: -0.01,
            div_yield2: -0.06,
            rate: 0.03,
            vol1: 0.20,
            vol2: 0.0,
            correlation: 0.0,
            expiry: 10.0,
        };
        let report = price_american_margrabe_double_boundary_report(&spec).unwrap();
        assert!(report.critical_horizon.is_none());
        let (bl_10, bu_10) = report.ratio_boundary_pair_at_tau(10.0).unwrap();
        assert!(1.0 < bl_10 && bl_10 < bu_10 && bu_10 < 6.0);
        assert!(
            (report.price - pde_v).abs() < 1e-4 * (1.0 + s / 100.0),
            "Case D perpetual band S={s}: qd_fp={} pde={} diff={:.3e}",
            report.price,
            pde_v,
            (report.price - pde_v).abs()
        );
    }

    // Verify QdFpScheme::Fast, HighPrecision, and QdPlus report entry points.
    let spec_cfg = AmericanMargrabeSpec {
        spot1: 120.0,
        spot2: 100.0,
        quantity1: 1.0,
        quantity2: 1.0,
        div_yield1: -0.02,
        div_yield2: -0.05,
        rate: 0.03,
        vol1: 0.20,
        vol2: 0.15,
        correlation: 0.0,
        expiry: 1.0,
    };
    let rep_fast =
        price_american_margrabe_double_boundary_report_with_scheme(&spec_cfg, QdFpScheme::Fast)
            .unwrap();
    let rep_hp = price_american_margrabe_double_boundary_report_with_scheme(
        &spec_cfg,
        QdFpScheme::HighPrecision,
    )
    .unwrap();
    let rep_qdp =
        price_american_margrabe_double_boundary_report_qd_plus(&spec_cfg, QdPlusConfig::default())
            .unwrap();
    assert!((rep_fast.price - rep_hp.price).abs() < 2e-4);
    assert!((rep_qdp.price - rep_hp.price).abs() < 5e-2);
}

#[test]
fn double_boundary_margrabe_cusp_regime_and_boundary_invariants() {
    let base = AmericanMargrabeSpec {
        spot1: 160.0,
        spot2: 100.0,
        quantity1: 1.0,
        quantity2: 1.0,
        div_yield1: -0.02,
        div_yield2: -0.05,
        rate: 0.01,
        vol1: 0.20,
        vol2: 0.15,
        correlation: 0.0,
        expiry: 5.0,
    };
    let ref_closed = price_american_margrabe_double_boundary_report(&base).unwrap();
    let tau_star = ref_closed
        .critical_horizon
        .expect("finite tau* expected for q1=-0.02, q2=-0.05, vol=0.25");
    let (bl_star, bu_star) = ref_closed.ratio_boundary_pair_at_tau(tau_star).unwrap();
    assert!((bl_star - bu_star).abs() < 1e-6);
    assert!(1.0 < bl_star && bl_star < 2.5);

    // Inspect nodes and boundary invariants on the closed report.
    assert_eq!(
        ref_closed.tau_nodes.len(),
        ref_closed.lower_ratio_boundary_nodes.len()
    );
    assert_eq!(
        ref_closed.tau_nodes.len(),
        ref_closed.upper_ratio_boundary_nodes.len()
    );
    assert_eq!(ref_closed.terminal_ratio_limits(), (1.0, 2.5));
    assert!((ref_closed.lower_ratio_boundary_nodes[0] - 1.0).abs() < 1e-13);
    assert!((ref_closed.upper_ratio_boundary_nodes[0] - 2.5).abs() < 1e-13);
    let last = ref_closed.tau_nodes.len() - 1;
    assert!((ref_closed.tau_nodes[last] - tau_star).abs() < 1e-12);
    assert!(
        (ref_closed.lower_ratio_boundary_nodes[last] - ref_closed.upper_ratio_boundary_nodes[last])
            .abs()
            < 1e-12
    );
    for k in 0..=last {
        let bl = ref_closed.lower_ratio_boundary_nodes[k];
        let bu = ref_closed.upper_ratio_boundary_nodes[k];
        assert!(1.0 - 1e-12 <= bl && bl <= bu + 1e-12 && bu <= 2.5 + 1e-12);
        let (bl_eval, bu_eval) = ref_closed
            .ratio_boundary_pair_at_tau(ref_closed.tau_nodes[k])
            .unwrap();
        assert!((bl_eval - bl).abs() < 1e-10);
        assert!((bu_eval - bu).abs() < 1e-10);
        assert_eq!(
            ref_closed.lower_ratio_boundary_at_tau(ref_closed.tau_nodes[k]),
            Some(bl_eval)
        );
        assert_eq!(
            ref_closed.upper_ratio_boundary_at_tau(ref_closed.tau_nodes[k]),
            Some(bu_eval)
        );
    }
    assert!(ref_closed.ratio_boundary_pair_at_tau(-0.1).is_none());
    assert!(ref_closed.ratio_boundary_pair_at_tau(f64::NAN).is_none());

    // Sweep expiry across the tau* cusp: T < tau* (shrinking band) -> T > tau* (collapsed cusp).
    let mut prev_gap = f64::INFINITY;
    for frac in [0.50, 0.80, 0.95, 0.99] {
        let t = frac * tau_star;
        let rep = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
            expiry: t,
            ..base
        })
        .unwrap();
        assert!(rep.critical_horizon.is_none(), "T={t} < tau*={tau_star}");
        let (bl, bu) = rep.ratio_boundary_pair_at_tau(t).unwrap();
        let gap = bu - bl;
        assert!(
            gap > 0.0 && gap < prev_gap,
            "band gap must shrink toward cusp: {gap} vs {prev_gap}"
        );
        prev_gap = gap;
    }

    // Just below and just above tau* must produce continuous option values with no jump.
    let t_lo = 0.995 * tau_star;
    let t_hi = 1.005 * tau_star;
    let rep_lo = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
        expiry: t_lo,
        ..base
    })
    .unwrap();
    let rep_hi = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
        expiry: t_hi,
        ..base
    })
    .unwrap();
    assert!(rep_lo.critical_horizon.is_none());
    let tau_hi = rep_hi
        .critical_horizon
        .expect("T > tau* must report critical_horizon");
    assert!((tau_hi - tau_star).abs() < 1e-10);
    let pde_lo = american_margrabe_pde_richardson(&[(160.0, 100.0)], -0.02, -0.05, 0.25, t_lo)[0];
    let pde_hi = american_margrabe_pde_richardson(&[(160.0, 100.0)], -0.02, -0.05, 0.25, t_hi)[0];
    assert!((rep_lo.price - pde_lo).abs() < 5e-5);
    assert!((rep_hi.price - pde_hi).abs() < 5e-5);
    assert!(((rep_hi.price - rep_lo.price) - (pde_hi - pde_lo)).abs() < 5e-5);
}

#[test]
fn double_boundary_margrabe_homogeneity_euler_and_put_call_symmetry() {
    let base = AmericanMargrabeSpec {
        spot1: 125.0,
        spot2: 100.0,
        quantity1: 1.4,
        quantity2: 1.1,
        div_yield1: -0.02,
        div_yield2: -0.05,
        rate: 0.03,
        vol1: 0.24,
        vol2: 0.18,
        correlation: 0.25,
        expiry: 4.0,
    };
    let rep0 = price_american_margrabe_double_boundary_report(&base).unwrap();
    let tau_star0 = rep0.critical_horizon.expect("closed horizon expected");
    let tau_probe = 0.5 * tau_star0;
    let (bl0, bu0) = rep0.ratio_boundary_pair_at_tau(tau_probe).unwrap();

    // 1. Exact 1-homogeneity across 10 orders of magnitude (verifying unit-strike scaling immunity).
    for &lam in &[1e-4, 0.37, 2.5, 1e4, 1e6] {
        let rep = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
            spot1: base.spot1 * lam,
            spot2: base.spot2 * lam,
            ..base
        })
        .unwrap();
        assert!(
            (rep.price - lam * rep0.price).abs() <= 1e-11 * lam * rep0.price.max(1.0),
            "1-homogeneity failed for lam={lam}: got={} exp={}",
            rep.price,
            lam * rep0.price
        );
        assert!(
            (rep.european_price - lam * rep0.european_price).abs()
                <= 1e-11 * lam * rep0.european_price.max(1.0)
        );
        assert!((rep.critical_horizon.unwrap() - tau_star0).abs() < 1e-13);
        let (bl, bu) = rep.ratio_boundary_pair_at_tau(tau_probe).unwrap();
        assert!((bl - bl0).abs() < 1e-13 && (bu - bu0).abs() < 1e-13);
    }

    // Quantity & volatility swap invariance.
    let rep_q = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
        spot1: base.spot1 / 3.0,
        quantity1: base.quantity1 * 3.0,
        spot2: base.spot2 * 2.0,
        quantity2: base.quantity2 / 2.0,
        vol1: base.vol2,
        vol2: base.vol1,
        ..base
    })
    .unwrap();
    assert!((rep_q.price - rep0.price).abs() < 1e-12);

    // 2. First-order and second-order Euler identities via Dual2<5>:
    //    S1*V_S1 + S2*V_S2 = V, Q1*V_Q1 + Q2*V_Q2 = V, V_r = 0,
    //    S1*V_S1S1 + S2*V_S1S2 = 0, S1*V_S1S2 + S2*V_S2S2 = 0.
    let d2_vars = [
        Dual2::<5>::variable(base.spot1, 0),
        Dual2::<5>::variable(base.spot2, 1),
        Dual2::<5>::variable(base.quantity1, 2),
        Dual2::<5>::variable(base.quantity2, 3),
        Dual2::<5>::variable(base.rate, 4),
    ];
    let rep_d2 = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
        spot1: d2_vars[0],
        spot2: d2_vars[1],
        quantity1: d2_vars[2],
        quantity2: d2_vars[3],
        div_yield1: Dual2::from_f64(base.div_yield1),
        div_yield2: Dual2::from_f64(base.div_yield2),
        rate: d2_vars[4],
        vol1: Dual2::from_f64(base.vol1),
        vol2: Dual2::from_f64(base.vol2),
        correlation: Dual2::from_f64(base.correlation),
        expiry: Dual2::from_f64(base.expiry),
    })
    .unwrap();
    let v = rep_d2.price;
    let euler_s = base.spot1 * v.d1[0] + base.spot2 * v.d1[1];
    let euler_q = base.quantity1 * v.d1[2] + base.quantity2 * v.d1[3];
    assert!(
        (euler_s - v.val).abs() < 1e-11,
        "Euler S: {euler_s} vs {}",
        v.val
    );
    assert!(
        (euler_q - v.val).abs() < 1e-11,
        "Euler Q: {euler_q} vs {}",
        v.val
    );
    assert_eq!(v.d1[4], 0.0, "rate sensitivity must be identically zero");
    assert_eq!(v.d2[4][4], 0.0);
    let euler2_a = base.spot1 * v.d2[0][0] + base.spot2 * v.d2[0][1];
    let euler2_b = base.spot1 * v.d2[0][1] + base.spot2 * v.d2[1][1];
    assert!(euler2_a.abs() < 1e-10, "2nd-order Euler A: {euler2_a}");
    assert!(euler2_b.abs() < 1e-10, "2nd-order Euler B: {euler2_b}");

    // 3. Exact McDonald-Schroeder put-call exchange symmetry vs 1D QD-FP Call & Put.
    let s = base.quantity1 * base.spot1;
    let x = base.quantity2 * base.spot2;
    let sigma_m = composite_vol_f64(base.vol1, base.vol2, base.correlation);
    let qd_call = price_qd_fp_american(
        &QdAmericanSpec {
            option_type: OptionType::Call,
            spot: s,
            strike: x,
            rate: base.div_yield2,
            div_yield: base.div_yield1,
            vol: sigma_m,
            expiry: base.expiry,
        },
        QdFpScheme::Accurate,
        QdFpEquation::Auto,
    )
    .unwrap();
    let qd_put = price_qd_fp_american(
        &QdAmericanSpec {
            option_type: OptionType::Put,
            spot: x,
            strike: s,
            rate: base.div_yield1,
            div_yield: base.div_yield2,
            vol: sigma_m,
            expiry: base.expiry,
        },
        QdFpScheme::Accurate,
        QdFpEquation::Auto,
    )
    .unwrap();
    assert!((rep0.price - qd_call.price).abs() < 1e-11);
    assert!((rep0.price - qd_put.price).abs() < 1e-11);
    assert!((tau_star0 - qd_put.boundary.critical_horizon().unwrap()).abs() < 1e-12);
    let (bl_put, bu_put) = qd_put.boundary.boundary_pair_at_tau(tau_probe).unwrap();
    assert!((bl0 - s / bu_put).abs() < 1e-11);
    assert!((bu0 - s / bl_put).abs() < 1e-11);

    // Swapping legs (Q2*S2 - Q1*S1)+ has q_eff = q2 < r_eff = q1 < 0 => never optimal to exercise early.
    let swapped = price_american_margrabe(&AmericanMargrabeSpec {
        spot1: base.spot2,
        spot2: base.spot1,
        quantity1: base.quantity2,
        quantity2: base.quantity1,
        div_yield1: base.div_yield2,
        div_yield2: base.div_yield1,
        rate: base.rate,
        vol1: base.vol2,
        vol2: base.vol1,
        correlation: base.correlation,
        expiry: base.expiry,
    })
    .unwrap();
    let swapped_euro = black_scholes_price(
        x,
        s,
        sigma_m,
        base.expiry,
        base.div_yield1,
        base.div_yield2,
        true,
    );
    assert!((swapped - swapped_euro).abs() < 1e-11);
    // European exchange parity + exact EEP identity.
    let parity_rhs = s * (-base.div_yield1 * base.expiry).exp()
        - x * (-base.div_yield2 * base.expiry).exp()
        + rep0.early_exercise_premium;
    assert!((rep0.price - swapped - parity_rhs).abs() < 1e-11);
}

#[test]
fn qd_plus_tiny_lower_boundary_preserves_volatility_derivatives() {
    fn price<T: Real>(vol: T) -> T {
        let put = QdAmericanSpec {
            option_type: OptionType::Put,
            spot: T::one(),
            strike: T::one(),
            rate: T::from_f64(-1e-14),
            div_yield: T::from_f64(-0.05),
            vol,
            expiry: T::one(),
        };
        price_qd_plus_american(&put, QdPlusConfig::default())
            .unwrap()
            .price
    }
    let (v, h) = (0.2, 1e-4);
    let (lo, mid, hi) = (price(v - h), price(v), price(v + h));
    let ad = price(Dual2::<1>::variable(v, 0));
    assert!((ad.val - mid).abs() < 1e-12);
    assert!((ad.d1[0] - (hi - lo) / (2. * h)).abs() < 1e-6);
    assert!((ad.d2[0][0] - (hi - 2. * mid + lo) / (h * h)).abs() < 1e-4);
}

#[test]
fn narrow_negative_rate_exercise_band_has_an_interior_solver_guess() {
    let put = QdAmericanSpec {
        option_type: OptionType::Put,
        spot: 1.,
        strike: 1.,
        rate: -0.05,
        div_yield: -0.05 - 1e-10,
        vol: 1e-6,
        expiry: 1.,
    };
    let result = price_qd_fp_american(&put, QdFpScheme::Accurate, QdFpEquation::Auto).unwrap();
    let horizon = result.boundary.critical_horizon().unwrap();
    assert!(0. < horizon && horizon < put.expiry);
    // At equal negative rate and yield, the European put dominates immediate
    // exercise. Raising the yield to the rate therefore gives an upper bound.
    let upper = black_scholes_price(1., 1., put.vol, 1., put.rate, put.rate, false);
    assert!(result.european_price <= result.price && result.price <= upper + 1e-13);
}

#[test]
fn near_comonotonic_margrabe_keeps_time_value_and_correlation_greeks() {
    let c = Dual2::<1>::from_value;
    let gap = f64::EPSILON;
    let spec = AmericanMargrabeSpec {
        spot1: c(100.),
        spot2: c(100.),
        quantity1: c(1e9),
        quantity2: c(1e9),
        div_yield1: c(0.),
        div_yield2: c(0.),
        rate: c(0.05),
        vol1: c(0.2),
        vol2: c(0.2),
        correlation: Dual2::variable(1. - gap, 0),
        expiry: c(1.),
    };
    // At zero yields early exercise has no premium. The next ATM Black
    // series term is smaller than roundoff at this composite volatility.
    let sigma = 0.2 * (2. * gap).sqrt();
    let expected = 1e11 * sigma / std::f64::consts::TAU.sqrt();
    for model in [
        AmericanMargrabeModel::QuantLibBjerksundStensland,
        AmericanMargrabeModel::BjerksundStensland2002,
        AmericanMargrabeModel::QdFp,
        AmericanMargrabeModel::QdPlus,
    ] {
        let px = price_american_margrabe_with_model(&spec, model).unwrap();
        assert!((px.val / expected - 1.).abs() < 1e-12, "{model:?}: {px:?}");
        assert!((px.d1[0] * (2. * gap) / expected + 1.).abs() < 1e-12);
        assert!((px.d2[0][0] * (4. * gap * gap) / expected + 1.).abs() < 1e-12);
    }

    let double = AmericanMargrabeSpec {
        div_yield1: c(-0.02),
        div_yield2: c(-0.05),
        ..spec
    };
    // At half correlation the relative volatility equals each quoted
    // volatility. Its square need not be representable.
    let tiny = AmericanMargrabeSpec {
        vol1: c(1e-200),
        vol2: c(1e-200),
        correlation: Dual2::variable(0.5, 0),
        ..spec
    };
    let price = price_american_margrabe_with_model(&tiny, AmericanMargrabeModel::QdFp).unwrap();
    let atm = 1e-189 / std::f64::consts::TAU.sqrt();
    assert!((price.val / atm - 1.).abs() < 1e-13, "{price:?}");
    assert!((price.d1[0] / atm + 1.).abs() < 1e-13);
    assert!((price.d2[0][0] / atm + 1.).abs() < 1e-13);
    let tiny_report = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
        div_yield1: double.div_yield1,
        div_yield2: double.div_yield2,
        ..tiny
    })
    .unwrap();
    assert_eq!(tiny_report.composite_vol.val, 1e-200);
    for expiry in [c(0.), c(1.)] {
        let report = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
            expiry,
            ..double
        })
        .unwrap();
        assert!((report.composite_vol.val / sigma - 1.).abs() < 1e-12);
    }

    let near_equal = AmericanMargrabeSpec {
        div_yield1: c(-0.05),
        div_yield2: c(-0.05 - 1e-13),
        ..spec
    };
    let report = price_american_margrabe_double_boundary_report(&near_equal).unwrap();
    assert!(report.european_price.val > 0. && report.price.val >= report.european_price.val);
    let invalid = QdPlusConfig {
        interpolation_points: 1,
        ..Default::default()
    };
    assert!(matches!(
        price_american_margrabe_double_boundary_report_qd_plus(&near_equal, invalid),
        Err(PartialLookbackMargrabeError::InvalidInput(_))
    ));

    let positive = AmericanMargrabeSpec {
        div_yield1: c(0.02),
        div_yield2: c(0.05),
        ..spec
    };
    let price = price_american_margrabe_with_model(&positive, AmericanMargrabeModel::QdFp).unwrap();
    let euro = black_scholes_price(1e11, 1e11, sigma, 1., 0.05, 0.02, true);
    assert!((price.val / euro - 1.).abs() < 1e-12);
}

#[test]
fn double_boundary_margrabe_zero_variance_limit_and_no_nan_lanes() {
    // Interior optimal exercise time t* = ln((q1*S)/(q2*X)) / (q1 - q2) in deterministic limit:
    // S = 300, X = 100, q1 = -0.02, q2 = -0.05, T = 20 => t* = ln(1.2) / 0.03 = 6.077385...
    let s = 300.0_f64;
    let x = 100.0_f64;
    let q1 = -0.02_f64;
    let q2 = -0.05_f64;
    let t = 20.0_f64;
    let t_star = ((q1 * s) / (q2 * x)).ln() / (q1 - q2);
    let expected_det = s * (-q1 * t_star).exp() - x * (-q2 * t_star).exp();
    let expected_euro = (s * (-q1 * t).exp() - x * (-q2 * t).exp()).max(0.0);
    assert!(expected_det > (s - x) + 3.0 && expected_det > expected_euro + 25.0);

    // 1. Comonotonic rho = +1, v1 = v2 = 0.20 => sigma_M = 0 (no 0/0 NaN lanes under Dual/Dual2/TapeVar).
    let det_cases = [
        ("rho=+1 equal vol", 0.20, 0.20, 1.0, t),
        ("zero vols rho=+1", 0.0, 0.0, 1.0, t),
        ("zero vols rho=-1", 0.0, 0.0, -1.0, t),
        ("expiry=0 equal vol rho=+1", 0.20, 0.20, 1.0, 0.0),
    ];
    for (label, v1, v2, rho, expiry) in det_cases {
        let spec_f64 = AmericanMargrabeSpec {
            spot1: s,
            spot2: x,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: q1,
            div_yield2: q2,
            rate: 0.03,
            vol1: v1,
            vol2: v2,
            correlation: rho,
            expiry,
        };
        let rep = price_american_margrabe_double_boundary_report(&spec_f64).unwrap();
        let px = price_american_margrabe(&spec_f64).unwrap();
        assert!((rep.price - px).abs() < 1e-13, "{label}");
        assert_eq!(rep.composite_vol, 0.0, "{label}");
        assert!(rep.critical_horizon.is_none(), "{label}");
        assert_eq!(rep.ratio_boundary_pair_at_tau(1.0), Some((1.0, q2 / q1)));
        if expiry > 0.0 {
            assert!(
                (rep.price - expected_det).abs() < 1e-12,
                "{label}: {} vs {expected_det}",
                rep.price
            );
            assert!(
                (rep.european_price - expected_euro).abs() < 1e-12,
                "{label}"
            );
        } else {
            assert!((rep.price - (s - x)).abs() < 1e-12, "{label}");
        }

        // Dual2<9> across all inputs including vol1, vol2, rho must remain strictly finite.
        let p0 = [s, x, q1, q2, 0.03, v1, v2, rho, expiry];
        let d2: [Dual2<9>; 9] = std::array::from_fn(|i| Dual2::<9>::variable(p0[i], i));
        let rep_d2 = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
            spot1: d2[0],
            spot2: d2[1],
            quantity1: Dual2::one(),
            quantity2: Dual2::one(),
            div_yield1: d2[2],
            div_yield2: d2[3],
            rate: d2[4],
            vol1: d2[5],
            vol2: d2[6],
            correlation: d2[7],
            expiry: d2[8],
        })
        .unwrap();
        assert!(
            rep_d2.price.all_lanes_finite(),
            "{label} Dual2 price non-finite"
        );
        assert!(
            rep_d2.composite_vol.all_lanes_finite(),
            "{label} Dual2 composite_vol non-finite"
        );
        if expiry > 0.0 {
            // Envelope theorem: dV/dS = exp(-q1*t*), dV/dX = -exp(-q2*t*).
            assert!((rep_d2.price.d1[0] - (-q1 * t_star).exp()).abs() < 1e-11);
            assert!((rep_d2.price.d1[1] + (-q2 * t_star).exp()).abs() < 1e-11);
            assert_eq!(rep_d2.price.d1[5], 0.0);
            assert_eq!(rep_d2.price.d1[6], 0.0);
            assert_eq!(rep_d2.price.d1[7], 0.0);
        }

        // TapeVar reverse-mode also produces finite zero-NaN gradients.
        let _guard = TapeScope::guard();
        let tv: [TapeVar<f64>; 9] =
            TapeScope::with_active(|tp| std::array::from_fn(|i| tp.variable(p0[i])));
        let tv_px = price_american_margrabe(&AmericanMargrabeSpec {
            spot1: tv[0],
            spot2: tv[1],
            quantity1: TapeVar::one(),
            quantity2: TapeVar::one(),
            div_yield1: tv[2],
            div_yield2: tv[3],
            rate: tv[4],
            vol1: tv[5],
            vol2: tv[6],
            correlation: tv[7],
            expiry: tv[8],
        })
        .unwrap();
        let grad = TapeScope::gradient_from(tv_px);
        for i in 0..9 {
            let gi = grad.get(tv[i].idx as usize);
            assert!(gi.is_finite(), "{label} TapeVar grad[{i}] not finite: {gi}");
            assert!((gi - rep_d2.price.d1[i]).abs() < 1e-11, "{label} grad[{i}]");
        }
    }

    // 2. Countermonotonic rho = -1, v1 = v2 = 0.20 => sigma_M = 0.40 (finite, smooth AD, matches PDE).
    let spec_neg1 = AmericanMargrabeSpec {
        spot1: 120.0,
        spot2: 100.0,
        quantity1: 1.0,
        quantity2: 1.0,
        div_yield1: -0.02,
        div_yield2: -0.05,
        rate: 0.03,
        vol1: 0.20,
        vol2: 0.20,
        correlation: -1.0,
        expiry: 1.0,
    };
    let rep_neg1 = price_american_margrabe_double_boundary_report(&spec_neg1).unwrap();
    assert!((rep_neg1.composite_vol - 0.40).abs() < 1e-14);
    let pde_neg1 = american_margrabe_pde_richardson(&[(120.0, 100.0)], -0.02, -0.05, 0.40, 1.0)[0];
    assert!((rep_neg1.price - pde_neg1).abs() < 3e-5);
    let d_neg1 = Dual::<1>::variable(-1.0, 0);
    let rep_neg1_d = price_american_margrabe_double_boundary_report(&AmericanMargrabeSpec {
        spot1: Dual::from_f64(120.0),
        spot2: Dual::from_f64(100.0),
        quantity1: Dual::one(),
        quantity2: Dual::one(),
        div_yield1: Dual::from_f64(-0.02),
        div_yield2: Dual::from_f64(-0.05),
        rate: Dual::from_f64(0.03),
        vol1: Dual::from_f64(0.20),
        vol2: Dual::from_f64(0.20),
        correlation: d_neg1,
        expiry: Dual::from_f64(1.0),
    })
    .unwrap();
    assert!(rep_neg1_d.price.all_lanes_finite());
    assert!((rep_neg1_d.composite_vol.d[0] - (-0.10)).abs() < 1e-12);

    // 3. Small-vol stochastic limit converges monotonically toward the deterministic interior max.
    let mut prev_err = f64::INFINITY;
    for &sig in &[0.08, 0.04, 0.02] {
        let px_sig = price_american_margrabe(&AmericanMargrabeSpec {
            spot1: s,
            spot2: x,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: q1,
            div_yield2: q2,
            rate: 0.03,
            vol1: sig,
            vol2: 0.0,
            correlation: 0.0,
            expiry: t,
        })
        .unwrap();
        let err = (px_sig - expected_det).abs();
        assert!(
            err < prev_err,
            "small-vol convergence failed at sig={sig}: {px_sig} vs {expected_det}"
        );
        prev_err = err;
    }
    assert!(
        prev_err < 1.5,
        "vol=0.02 should approach deterministic interior maximum: err={prev_err}"
    );
}

#[test]
fn double_boundary_margrabe_dual_dual2_tapevar_ad_vs_central_fd_and_rollback() {
    let scheme = QdFpScheme::Legendre {
        l: 16,
        m: 5,
        n: 11,
        p: 32,
    };
    // Parameters: [spot1, spot2, q1, q2, rate, vol1, vol2, rho, expiry]
    let steps = [1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4];
    let configs = [
        (
            "open_below_band",
            [115.0, 100.0, -0.02, -0.05, 0.03, 0.22, 0.16, 0.25, 1.0],
        ),
        (
            "open_above_band",
            [280.0, 100.0, -0.02, -0.05, 0.03, 0.22, 0.16, 0.25, 1.0],
        ),
        (
            "open_inside_band",
            [180.0, 100.0, -0.02, -0.05, 0.03, 0.22, 0.16, 0.25, 1.0],
        ),
        (
            "closed_horizon",
            [130.0, 100.0, -0.02, -0.05, 0.03, 0.24, 0.18, 0.20, 5.0],
        ),
    ];

    for (label, x0) in configs {
        let build_spec = |p: [f64; 9]| AmericanMargrabeSpec {
            spot1: p[0],
            spot2: p[1],
            quantity1: 1.25,
            quantity2: 0.90,
            div_yield1: p[2],
            div_yield2: p[3],
            rate: p[4],
            vol1: p[5],
            vol2: p[6],
            correlation: p[7],
            expiry: p[8],
        };
        let eval_rep = |p: [f64; 9]| -> AmericanMargrabeDoubleBoundaryReport<f64> {
            price_american_margrabe_double_boundary_report_with_scheme(&build_spec(p), scheme)
                .unwrap()
        };
        let rep0 = eval_rep(x0);
        let p0 = rep0.price;

        let mut fd1 = [0.0; 9];
        let mut fd2_diag = [0.0; 9];
        let mut fd1_tau = [0.0; 9];
        let mut fd1_bl = [0.0; 9];
        let mut fd1_bu = [0.0; 9];
        let tau_probe = 0.5 * rep0.critical_horizon.unwrap_or(x0[8]);
        let (bl0, bu0) = rep0.ratio_boundary_pair_at_tau(tau_probe).unwrap();

        for i in 0..9 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += steps[i];
            xm[i] -= steps[i];
            let rp = eval_rep(xp);
            let rm = eval_rep(xm);
            fd1[i] = (rp.price - rm.price) / (2.0 * steps[i]);
            fd2_diag[i] = (rp.price - 2.0 * p0 + rm.price) / (steps[i] * steps[i]);
            if let (Some(tp), Some(tm)) = (rp.critical_horizon, rm.critical_horizon) {
                fd1_tau[i] = (tp - tm) / (2.0 * steps[i]);
            }
            let (blp, bup) = rp.ratio_boundary_pair_at_tau(tau_probe).unwrap();
            let (blm, bum) = rm.ratio_boundary_pair_at_tau(tau_probe).unwrap();
            fd1_bl[i] = (blp - blm) / (2.0 * steps[i]);
            fd1_bu[i] = (bup - bum) / (2.0 * steps[i]);
        }

        // Dual<9>
        let xd: [Dual<9>; 9] = std::array::from_fn(|i| Dual::<9>::variable(x0[i], i));
        let rep_d = price_american_margrabe_double_boundary_report_with_scheme(
            &AmericanMargrabeSpec {
                spot1: xd[0],
                spot2: xd[1],
                quantity1: Dual::from_f64(1.25),
                quantity2: Dual::from_f64(0.90),
                div_yield1: xd[2],
                div_yield2: xd[3],
                rate: xd[4],
                vol1: xd[5],
                vol2: xd[6],
                correlation: xd[7],
                expiry: xd[8],
            },
            scheme,
        )
        .unwrap();
        assert!((rep_d.price.val - p0).abs() < 1e-12);
        let (bl_d, bu_d) = rep_d
            .ratio_boundary_pair_at_tau(Dual::from_f64(tau_probe))
            .unwrap();
        assert!((bl_d.val - bl0).abs() < 1e-12 && (bu_d.val - bu0).abs() < 1e-12);

        for i in 0..9 {
            let tol1 = 1e-4 * (1.0 + fd1[i].abs());
            assert!(
                (rep_d.price.d[i] - fd1[i]).abs() < tol1,
                "{label} Dual price[{i}]: ad={} fd={}",
                rep_d.price.d[i],
                fd1[i]
            );
            let tol_b = 5e-4 * (1.0 + fd1_bl[i].abs().max(fd1_bu[i].abs()));
            assert!(
                (bl_d.d[i] - fd1_bl[i]).abs() < tol_b,
                "{label} Dual b_l[{i}]: ad={} fd={}",
                bl_d.d[i],
                fd1_bl[i]
            );
            assert!(
                (bu_d.d[i] - fd1_bu[i]).abs() < tol_b,
                "{label} Dual b_u[{i}]: ad={} fd={}",
                bu_d.d[i],
                fd1_bu[i]
            );
            if let Some(tau_d) = rep_d.critical_horizon {
                let tol_t = 5e-4 * (1.0 + fd1_tau[i].abs());
                assert!(
                    (tau_d.d[i] - fd1_tau[i]).abs() < tol_t,
                    "{label} Dual tau*[{i}]: ad={} fd={}",
                    tau_d.d[i],
                    fd1_tau[i]
                );
            }
        }

        // Dual2<9>
        let xd2: [Dual2<9>; 9] = std::array::from_fn(|i| Dual2::<9>::variable(x0[i], i));
        let rep_d2 = price_american_margrabe_double_boundary_report_with_scheme(
            &AmericanMargrabeSpec {
                spot1: xd2[0],
                spot2: xd2[1],
                quantity1: Dual2::from_f64(1.25),
                quantity2: Dual2::from_f64(0.90),
                div_yield1: xd2[2],
                div_yield2: xd2[3],
                rate: xd2[4],
                vol1: xd2[5],
                vol2: xd2[6],
                correlation: xd2[7],
                expiry: xd2[8],
            },
            scheme,
        )
        .unwrap();
        for i in 0..9 {
            assert!(
                (rep_d2.price.d1[i] - rep_d.price.d[i]).abs() < 1e-10 * (1.0 + fd1[i].abs()),
                "{label} Dual2 1st[{i}]"
            );
            let tol2 = 5e-3 * (1.0 + fd2_diag[i].abs());
            assert!(
                (rep_d2.price.d2[i][i] - fd2_diag[i]).abs() < tol2,
                "{label} Dual2 2nd[{i}]: ad={} fd={}",
                rep_d2.price.d2[i][i],
                fd2_diag[i]
            );
        }

        // TapeVar reverse-mode parity against Dual<9>
        let _guard = TapeScope::guard();
        let tv: [TapeVar<f64>; 9] =
            TapeScope::with_active(|t| std::array::from_fn(|i| t.variable(x0[i])));
        let rep_tv = price_american_margrabe_double_boundary_report_with_scheme(
            &AmericanMargrabeSpec {
                spot1: tv[0],
                spot2: tv[1],
                quantity1: TapeVar::from_f64(1.25),
                quantity2: TapeVar::from_f64(0.90),
                div_yield1: tv[2],
                div_yield2: tv[3],
                rate: tv[4],
                vol1: tv[5],
                vol2: tv[6],
                correlation: tv[7],
                expiry: tv[8],
            },
            scheme,
        )
        .unwrap();
        let grad = TapeScope::gradient_from(rep_tv.price);
        for i in 0..9 {
            let gi = grad.get(tv[i].idx as usize);
            assert!(
                (gi - rep_d.price.d[i]).abs() < 1e-10 * (1.0 + fd1[i].abs()),
                "{label} TapeVar[{i}]: tv={gi} dual={}",
                rep_d.price.d[i]
            );
        }
    }

    // QD+ double-boundary Dual/TapeVar AD vs central FD on closed horizon.
    {
        let x0 = [130.0, 100.0, -0.02, -0.05, 0.03, 0.24, 0.18, 0.20, 5.0];
        let eval_qdp = |p: [f64; 9]| {
            price_american_margrabe_with_model(
                &AmericanMargrabeSpec {
                    spot1: p[0],
                    spot2: p[1],
                    quantity1: 1.0,
                    quantity2: 1.0,
                    div_yield1: p[2],
                    div_yield2: p[3],
                    rate: p[4],
                    vol1: p[5],
                    vol2: p[6],
                    correlation: p[7],
                    expiry: p[8],
                },
                AmericanMargrabeModel::QdPlus,
            )
            .unwrap()
        };
        let xd: [Dual<9>; 9] = std::array::from_fn(|i| Dual::<9>::variable(x0[i], i));
        let qdp_d = price_american_margrabe_with_model(
            &AmericanMargrabeSpec {
                spot1: xd[0],
                spot2: xd[1],
                quantity1: Dual::one(),
                quantity2: Dual::one(),
                div_yield1: xd[2],
                div_yield2: xd[3],
                rate: xd[4],
                vol1: xd[5],
                vol2: xd[6],
                correlation: xd[7],
                expiry: xd[8],
            },
            AmericanMargrabeModel::QdPlus,
        )
        .unwrap();
        for i in 0..9 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += steps[i];
            xm[i] -= steps[i];
            let fd = (eval_qdp(xp) - eval_qdp(xm)) / (2.0 * steps[i]);
            assert!(
                (qdp_d.d[i] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                "QD+ Dual[{i}]: ad={} fd={fd}",
                qdp_d.d[i]
            );
        }
    }

    // TapeScope::rollback_on_err leaves ArenaTape length unchanged on errors across all entry points.
    let _guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.variable(120.0));
    let before = TapeScope::with_active(|t| t.len());

    // 1) Report called outside double-boundary regime (q1 > 0).
    let non_db = AmericanMargrabeSpec {
        spot1: s_tv,
        spot2: TapeVar::from_f64(100.0),
        quantity1: TapeVar::one(),
        quantity2: TapeVar::one(),
        div_yield1: TapeVar::from_f64(0.03),
        div_yield2: TapeVar::from_f64(0.02),
        rate: TapeVar::from_f64(0.05),
        vol1: TapeVar::from_f64(0.20),
        vol2: TapeVar::from_f64(0.15),
        correlation: TapeVar::from_f64(0.25),
        expiry: TapeVar::from_f64(1.0),
    };
    assert!(matches!(
        price_american_margrabe_double_boundary_report(&non_db),
        Err(PartialLookbackMargrabeError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2) Invalid volatility / correlation / scheme config on both price and report entry points.
    let bad_vol = AmericanMargrabeSpec {
        div_yield1: TapeVar::from_f64(-0.02),
        div_yield2: TapeVar::from_f64(-0.05),
        vol1: TapeVar::from_f64(-0.20),
        ..non_db
    };
    assert!(price_american_margrabe(&bad_vol).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(price_american_margrabe_double_boundary_report(&bad_vol).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let bad_scheme = QdFpScheme::Legendre {
        l: 0,
        m: 5,
        n: 11,
        p: 32,
    };
    let valid_db = AmericanMargrabeSpec {
        div_yield1: TapeVar::from_f64(-0.02),
        div_yield2: TapeVar::from_f64(-0.05),
        ..non_db
    };
    let overflow = AmericanMargrabeSpec {
        quantity1: TapeVar::from_f64(f64::MAX),
        expiry: TapeVar::zero(),
        ..valid_db
    };
    assert!(price_american_margrabe(&overflow).is_err());
    assert!(price_american_margrabe_double_boundary_report(&overflow).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let extreme_yields = AmericanMargrabeSpec {
        div_yield1: TapeVar::from_f64(-800.),
        div_yield2: TapeVar::from_f64(-800.),
        expiry: TapeVar::one(),
        ..valid_db
    };
    assert!(matches!(
        price_american_margrabe(&extreme_yields),
        Err(PartialLookbackMargrabeError::NumericalFailure(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let extreme_boundary = AmericanMargrabeSpec {
        div_yield1: TapeVar::from_f64(-1e-310),
        div_yield2: TapeVar::from_f64(-1.),
        expiry: TapeVar::zero(),
        ..valid_db
    };
    assert!(matches!(
        price_american_margrabe_double_boundary_report(&extreme_boundary),
        Err(PartialLookbackMargrabeError::NumericalFailure(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        price_american_margrabe_double_boundary_report_with_scheme(&valid_db, bad_scheme).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let bad_qdp = QdPlusConfig {
        interpolation_points: 1,
        ..QdPlusConfig::default()
    };
    assert!(price_american_margrabe_double_boundary_report_qd_plus(&valid_db, bad_qdp).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Non-finite AD derivative lanes (even on rate) must be rejected cleanly.
    let mut nan_rate = Dual::<1>::from_f64(0.03);
    nan_rate.d[0] = f64::NAN;
    let bad_lane_spec = AmericanMargrabeSpec {
        spot1: Dual::from_f64(120.0),
        spot2: Dual::from_f64(100.0),
        quantity1: Dual::one(),
        quantity2: Dual::one(),
        div_yield1: Dual::from_f64(-0.02),
        div_yield2: Dual::from_f64(-0.05),
        rate: nan_rate,
        vol1: Dual::from_f64(0.20),
        vol2: Dual::from_f64(0.15),
        correlation: Dual::from_f64(0.25),
        expiry: Dual::from_f64(1.0),
    };
    assert!(matches!(
        price_american_margrabe(&bad_lane_spec),
        Err(PartialLookbackMargrabeError::InvalidInput(_))
    ));
    assert!(matches!(
        price_american_margrabe_double_boundary_report(&bad_lane_spec),
        Err(PartialLookbackMargrabeError::InvalidInput(_))
    ));
}

#[test]
fn double_boundary_default_accurate_ad_single_boundary_models_and_extreme_ratios() {
    // 1. Default auto-routed `price_american_margrabe` (QdFp Accurate + TanhSinh) AD with rho < 0.
    let x0 = [115.0, 100.0, -0.02, -0.05, 0.03, 0.18, 0.14, -0.35, 1.2];
    let steps = [1e-3, 1e-3, 1e-5, 1e-5, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4];
    let eval_default = |p: [f64; 9]| {
        price_american_margrabe(&AmericanMargrabeSpec {
            spot1: p[0],
            spot2: p[1],
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: p[2],
            div_yield2: p[3],
            rate: p[4],
            vol1: p[5],
            vol2: p[6],
            correlation: p[7],
            expiry: p[8],
        })
        .unwrap()
    };
    let p0 = eval_default(x0);
    let mut fd1 = [0.0; 9];
    let mut fd2 = [0.0; 9];
    for i in 0..9 {
        let mut xp = x0;
        let mut xm = x0;
        xp[i] += steps[i];
        xm[i] -= steps[i];
        let pp = eval_default(xp);
        let pm = eval_default(xm);
        fd1[i] = (pp - pm) / (2.0 * steps[i]);
        fd2[i] = (pp - 2.0 * p0 + pm) / (steps[i] * steps[i]);
    }

    let xd: [Dual<9>; 9] = std::array::from_fn(|i| Dual::<9>::variable(x0[i], i));
    let px_d = price_american_margrabe(&AmericanMargrabeSpec {
        spot1: xd[0],
        spot2: xd[1],
        quantity1: Dual::one(),
        quantity2: Dual::one(),
        div_yield1: xd[2],
        div_yield2: xd[3],
        rate: xd[4],
        vol1: xd[5],
        vol2: xd[6],
        correlation: xd[7],
        expiry: xd[8],
    })
    .unwrap();
    let xd2: [Dual2<9>; 9] = std::array::from_fn(|i| Dual2::<9>::variable(x0[i], i));
    let px_d2 = price_american_margrabe(&AmericanMargrabeSpec {
        spot1: xd2[0],
        spot2: xd2[1],
        quantity1: Dual2::one(),
        quantity2: Dual2::one(),
        div_yield1: xd2[2],
        div_yield2: xd2[3],
        rate: xd2[4],
        vol1: xd2[5],
        vol2: xd2[6],
        correlation: xd2[7],
        expiry: xd2[8],
    })
    .unwrap();
    let _guard = TapeScope::guard();
    let tv: [TapeVar<f64>; 9] =
        TapeScope::with_active(|t| std::array::from_fn(|i| t.variable(x0[i])));
    let px_tv = price_american_margrabe(&AmericanMargrabeSpec {
        spot1: tv[0],
        spot2: tv[1],
        quantity1: TapeVar::one(),
        quantity2: TapeVar::one(),
        div_yield1: tv[2],
        div_yield2: tv[3],
        rate: tv[4],
        vol1: tv[5],
        vol2: tv[6],
        correlation: tv[7],
        expiry: tv[8],
    })
    .unwrap();
    let grad = TapeScope::gradient_from(px_tv);
    for i in 0..9 {
        let tol1 = 1e-4 * (1.0 + fd1[i].abs());
        assert!(
            (px_d.d[i] - fd1[i]).abs() < tol1,
            "Accurate Dual[{i}]: {} vs {}",
            px_d.d[i],
            fd1[i]
        );
        assert!((px_d2.d1[i] - px_d.d[i]).abs() < 1e-10 * (1.0 + fd1[i].abs()));
        assert!(
            (px_d2.d2[i][i] - fd2[i]).abs() < 5e-3 * (1.0 + fd2[i].abs()),
            "Accurate Dual2[{i}]: {} vs {}",
            px_d2.d2[i][i],
            fd2[i]
        );
        let gi = grad.get(tv[i].idx as usize);
        assert!((gi - px_d.d[i]).abs() < 1e-10 * (1.0 + fd1[i].abs()));
    }

    // 2. AmericanMargrabeModel::QdFp & QdPlus work cleanly across non-double-boundary regimes too.
    let single_cases = [
        ("positive_carry", 0.06, 0.04),
        ("zero_q1_neg_q2", 0.0, -0.04),
        ("never_optimal_neg", -0.05, -0.02),
    ];
    for (label, q1, q2) in single_cases {
        let spec = AmericanMargrabeSpec {
            spot1: 105.0,
            spot2: 100.0,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: q1,
            div_yield2: q2,
            rate: 0.05,
            vol1: 0.20,
            vol2: 0.15,
            correlation: 0.20,
            expiry: 1.0,
        };
        let v_qdfp =
            price_american_margrabe_with_model(&spec, AmericanMargrabeModel::QdFp).unwrap();
        let v_qdplus =
            price_american_margrabe_with_model(&spec, AmericanMargrabeModel::QdPlus).unwrap();
        let sigma_m = composite_vol_f64(0.20, 0.15, 0.20);
        let v_binom = american_margrabe_crr_binomial(105.0, 100.0, q1, q2, sigma_m, 1.0, 2000);
        assert!(
            (v_qdfp - v_binom).abs() < 5e-3,
            "{label}: qdfp={v_qdfp} binom={v_binom}"
        );
        assert!(
            (v_qdplus - v_binom).abs() < 5e-2,
            "{label}: qdplus={v_qdplus} binom={v_binom}"
        );
    }

    // 3. Extreme moneyness ratios (including X/S < 42*EPS^2 underflow) remain finite and preserve boundaries.
    for &(s1, s2) in &[(100_000.0, 100.0), (0.1, 100.0), (1e31, 1.0)] {
        let spec = AmericanMargrabeSpec {
            spot1: s1,
            spot2: s2,
            quantity1: 1.0,
            quantity2: 1.0,
            div_yield1: -0.02,
            div_yield2: -0.05,
            rate: 0.03,
            vol1: 0.20,
            vol2: 0.15,
            correlation: 0.0,
            expiry: 1.0,
        };
        let rep = price_american_margrabe_double_boundary_report(&spec).unwrap();
        let intrinsic = (s1 - s2).max(0.0);
        assert!(rep.price.is_finite() && rep.european_price.is_finite());
        assert!(rep.price + 1e-10 * s1.max(s2) >= rep.european_price.max(intrinsic));
        assert!(!rep.lower_ratio_boundary_nodes.is_empty());
        assert_eq!(
            rep.lower_ratio_boundary_nodes.len(),
            rep.upper_ratio_boundary_nodes.len()
        );
    }

    // 4. Low-composite-vol near-comonotonic double-boundary regime (dv in 1e-7..=3e-4)
    //    must succeed cleanly for both QdFp and QdPlus across T = 1 and T = 20.
    for &expiry in &[1.0, 20.0] {
        for &dv in &[1e-7, 1e-6, 1e-4, 3e-4] {
            let spec = AmericanMargrabeSpec {
                spot1: 105.0,
                spot2: 100.0,
                quantity1: 1.0,
                quantity2: 1.0,
                div_yield1: -0.02,
                div_yield2: -0.05,
                rate: 0.03,
                vol1: 0.20,
                vol2: 0.20 + dv,
                correlation: 1.0,
                expiry,
            };
            let px_fp =
                price_american_margrabe_with_model(&spec, AmericanMargrabeModel::QdFp).unwrap();
            let px_qp =
                price_american_margrabe_with_model(&spec, AmericanMargrabeModel::QdPlus).unwrap();
            let rep = price_american_margrabe_double_boundary_report(&spec).unwrap();
            assert!(px_fp.is_finite() && px_qp.is_finite() && rep.price.is_finite());
            assert!(px_fp + 1e-10 >= (spec.spot1 - spec.spot2).max(0.0));
            assert!(px_qp + 1e-10 >= (spec.spot1 - spec.spot2).max(0.0));
        }
    }
}
