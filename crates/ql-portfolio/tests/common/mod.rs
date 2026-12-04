#![allow(dead_code)]

use ql_ad::{Dual, Dual2, TapeScope, TapeVar};
use ql_models::HestonParams;
use ql_portfolio::{MarketSnapshot, PortfolioTrade};
use ql_time::Date;

pub fn default_convertible_market() -> MarketSnapshot {
    MarketSnapshot {
        ref_date: Date::from_ymd(2024, 1, 1).unwrap(),
        ois_quotes: [0.02, 0.021, 0.022],
        fwd_quotes: [0.025, 0.026, 0.027],
        inflation_quotes: vec![],
        heston_params: HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.7,
        },
        eq_spot: 103.0,
        eq_vol: 0.2,
    }
}

pub fn default_convertible_trade(id: usize) -> PortfolioTrade {
    PortfolioTrade::ConvertibleBond {
        id,
        notional: 5_000_000.0,
        maturity_tenor_idx: 2,
        conversion_ratio: 1.0,
        coupon_rate: 0.02,
        credit_spread: 0.015,
        call_price: Some(130.0),
        put_price: Some(95.0),
        steps: 24,
    }
}

pub fn central_fd_grad<const N: usize>(
    f: impl Fn(&[f64; N]) -> f64,
    base: &[f64; N],
    i: usize,
    h: f64,
) -> f64 {
    let mut p_plus = *base;
    let mut p_minus = *base;
    p_plus[i] += h;
    p_minus[i] -= h;
    (f(&p_plus) - f(&p_minus)) / (2.0 * h)
}

pub fn central_fd_hessian_2nd<const N: usize>(
    f: impl Fn(&[f64; N]) -> f64,
    base: &[f64; N],
    f0: f64,
    i: usize,
    j: usize,
    h: f64,
) -> f64 {
    if i == j {
        let mut p_plus = *base;
        let mut p_minus = *base;
        p_plus[i] += h;
        p_minus[i] -= h;
        (f(&p_plus) - 2.0 * f0 + f(&p_minus)) / (h * h)
    } else {
        let mut pp = *base;
        let mut pm = *base;
        let mut mp = *base;
        let mut mm = *base;
        pp[i] += h;
        pp[j] += h;
        pm[i] += h;
        pm[j] -= h;
        mp[i] -= h;
        mp[j] += h;
        mm[i] -= h;
        mm[j] -= h;
        (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * h * h)
    }
}

pub fn central_fd_hessian_4th<const N: usize>(
    f: impl Fn(&[f64; N]) -> f64,
    base: &[f64; N],
    y0: f64,
    i: usize,
    j: usize,
) -> f64 {
    let hi = 2e-3 * base[i].abs().max(0.05);
    let hj = 2e-3 * base[j].abs().max(0.05);
    if i == j {
        let eval_shift = |mult: f64| {
            let mut p = *base;
            p[i] += mult * hi;
            f(&p)
        };
        (-eval_shift(2.0) + 16.0 * eval_shift(1.0) - 30.0 * y0 + 16.0 * eval_shift(-1.0)
            - eval_shift(-2.0))
            / (12.0 * hi * hi)
    } else {
        let stencil = |si: f64, sj: f64| {
            let mut pp = *base;
            let mut pm = *base;
            let mut mp = *base;
            let mut mm = *base;
            pp[i] += si;
            pp[j] += sj;
            pm[i] += si;
            pm[j] -= sj;
            mp[i] -= si;
            mp[j] += sj;
            mm[i] -= si;
            mm[j] -= sj;
            (f(&pp) - f(&pm) - f(&mp) + f(&mm)) / (4.0 * si * sj)
        };
        (4.0 * stencil(hi, hj) - stencil(2.0 * hi, 2.0 * hj)) / 3.0
    }
}

pub struct Dual2FdCheck {
    pub d2_count: usize,
    pub h1: f64,
    pub h2: f64,
    pub d1_tol: fn(f64) -> f64,
    pub d2_tol: fn(f64) -> f64,
}

impl Dual2FdCheck {
    pub fn first_order(h1: f64, d1_tol: fn(f64) -> f64) -> Self {
        Self {
            d2_count: 0,
            h1,
            h2: 0.0,
            d1_tol,
            d2_tol: |_| 0.0,
        }
    }
}

pub fn assert_dual2_jets_match_central_fd<const N: usize, const M: usize>(
    eval: impl Fn([f64; N]) -> [f64; M],
    base: [f64; N],
    jets: [&Dual2<N>; M],
    cfg: &Dual2FdCheck,
) {
    for i in 0..N {
        let mut qp = base;
        let mut qm = base;
        qp[i] += cfg.h1;
        qm[i] -= cfg.h1;
        let vp = eval(qp);
        let vm = eval(qm);
        for (m, jet) in jets.iter().enumerate() {
            let fd = (vp[m] - vm[m]) / (2.0 * cfg.h1);
            assert!(
                (fd - jet.d1[i]).abs() < (cfg.d1_tol)(jet.d1[i]),
                "metric {m} coord {i}: fd={fd} ad={}",
                jet.d1[i]
            );
        }
    }
    if cfg.d2_count == 0 {
        return;
    }
    let v0 = eval(base);
    for i in 0..N {
        let mut qp = base;
        let mut qm = base;
        qp[i] += cfg.h2;
        qm[i] -= cfg.h2;
        let vp = eval(qp);
        let vm = eval(qm);
        for (m, jet) in jets.iter().take(cfg.d2_count).enumerate() {
            let fd_ii = (vp[m] - 2.0 * v0[m] + vm[m]) / (cfg.h2 * cfg.h2);
            assert!(
                (fd_ii - jet.d2[i][i]).abs() < (cfg.d2_tol)(jet.d2[i][i]),
                "metric {m} d2[{i}][{i}]: fd={fd_ii} ad={}",
                jet.d2[i][i]
            );
        }
        for j in (i + 1)..N {
            let mut qpp = base;
            let mut qpm = base;
            let mut qmp = base;
            let mut qmm = base;
            qpp[i] += cfg.h2;
            qpp[j] += cfg.h2;
            qpm[i] += cfg.h2;
            qpm[j] -= cfg.h2;
            qmp[i] -= cfg.h2;
            qmp[j] += cfg.h2;
            qmm[i] -= cfg.h2;
            qmm[j] -= cfg.h2;
            let vpp = eval(qpp);
            let vpm = eval(qpm);
            let vmp = eval(qmp);
            let vmm = eval(qmm);
            let denom = 4.0 * cfg.h2 * cfg.h2;
            for (m, jet) in jets.iter().take(cfg.d2_count).enumerate() {
                let fd_ij = (vpp[m] - vpm[m] - vmp[m] + vmm[m]) / denom;
                assert!(
                    (fd_ij - jet.d2[i][j]).abs() < (cfg.d2_tol)(jet.d2[i][j]),
                    "metric {m} d2[{i}][{j}]: fd={fd_ij} ad={}",
                    jet.d2[i][j]
                );
            }
        }
    }
}

pub fn eval_dual_and_dual2<const N: usize>(
    base: &[f64; N],
    eval_d1: impl FnOnce(&[Dual<N>; N]) -> Dual<N>,
    eval_d2: impl FnOnce(&[Dual2<N>; N]) -> Dual2<N>,
) -> (Dual<N>, Dual2<N>) {
    let d1_in: [Dual<N>; N] = core::array::from_fn(|i| Dual::variable(base[i], i));
    let d2_in: [Dual2<N>; N] = core::array::from_fn(|i| Dual2::variable(base[i], i));
    (eval_d1(&d1_in), eval_d2(&d2_in))
}

pub fn eval_tape_vjp<const N: usize>(
    base: &[f64; N],
    eval: impl FnOnce(&[TapeVar<f64>; N]) -> TapeVar<f64>,
) -> [f64; N] {
    let guard = TapeScope::guard();
    let inputs: [TapeVar<f64>; N] =
        core::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
    let y = eval(&inputs);
    let adj = TapeScope::gradient_from(y);
    let grad = core::array::from_fn(|i| adj.gradient(inputs[i]));
    let _ = guard.stop();
    grad
}

pub fn eval_tape_hessian<const N: usize>(
    base: &[f64; N],
    eval: impl FnOnce(&[TapeVar<f64>; N]) -> TapeVar<f64>,
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let guard = TapeScope::guard_with_hessian();
    let inputs: [TapeVar<f64>; N] =
        core::array::from_fn(|i| TapeScope::with_active(|t| t.input(base[i])));
    let y = eval(&inputs);
    let mut tape = guard.stop().unwrap();
    let out = tape.value_grad_and_hessian(&y, &inputs);
    tape.clear();
    out
}

pub fn assert_hessian_matches_fd<const N: usize>(
    label: &str,
    d2: &[[f64; N]; N],
    f: impl Fn(&[f64; N]) -> f64,
    base: &[f64; N],
    f0: f64,
    h2: f64,
    tol: f64,
) {
    for (i, row) in d2.iter().enumerate() {
        for (j, &d2_ij) in row.iter().enumerate().skip(i) {
            let fd = central_fd_hessian_2nd(&f, base, f0, i, j, h2);
            assert!(
                (d2_ij - fd).abs() < tol,
                "{label} Hessian ({i},{j}) mismatch: got {d2_ij}, fd {fd}",
            );
        }
    }
}
