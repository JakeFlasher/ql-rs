use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_rates::{
    BermudanSwaption, EuropeanSwaption, G2PlusPlus, G2ppBermudanSwaptionEngine, SwaptionSettlement,
};
use ql_time::Date;
use std::sync::OnceLock;

fn model<T: Real>() -> G2PlusPlus<T> {
    G2PlusPlus {
        a: T::from_f64(0.1),
        sigma: T::from_f64(0.01),
        b: T::from_f64(0.3),
        eta: T::from_f64(0.015),
        rho: T::from_f64(-0.75),
    }
}

fn swap(multi: bool) -> BermudanSwaption {
    BermudanSwaption {
        notional: 1e6,
        strike: 0.025,
        exercise_times: if multi { vec![1.0, 2.0] } else { vec![1.0] },
        swap_times: vec![1.0, 2.0, 3.0],
        is_payer: true,
        settlement: SwaptionSettlement::Physical,
    }
}

fn european(s: &BermudanSwaption) -> EuropeanSwaption {
    EuropeanSwaption {
        notional: s.notional,
        strike: s.strike,
        expiry: s.exercise_times[0],
        swap_times: s.swap_times.clone(),
        is_payer: s.is_payer,
        settlement: s.settlement,
    }
}

fn price<T: Real>(rates: [T; 2], s: &BermudanSwaption, shared: bool, order: usize) -> T {
    price_on_grid(rates, s, shared, G2ppBermudanSwaptionEngine::new(7, order))
}

fn price_on_grid<T: Real>(
    rates: [T; 2],
    s: &BermudanSwaption,
    shared: bool,
    engine: G2ppBermudanSwaptionEngine,
) -> T {
    let date = Date::from_ymd(2025, 1, 1).unwrap();
    let ois = FlatForwardCurve::new(date, rates[0]);
    let fwd = FlatForwardCurve::new(date, rates[1]);
    if shared {
        engine.price(&model(), &ois, s)
    } else {
        engine.price_dual_curve(&model(), &ois, &fwd, s)
    }
}

fn close(actual: f64, expected: f64, absolute: f64, relative: f64) {
    assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= absolute + relative * expected.abs(),
        "actual={actual:.15e}, expected={expected:.15e}, error={:.6e}",
        actual - expected
    );
}

fn same_primal(actual: f64, expected: f64) {
    assert!(actual.is_finite() && expected.is_finite());
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "actual={actual:.17e}, expected={expected:.17e}, ULP distance={}",
        actual.to_bits().abs_diff(expected.to_bits())
    );
}

fn check_backends(rates: [f64; 2], s: &BermudanSwaption, shared: bool, order: usize) -> Dual2<2> {
    let scalar = price(rates, s, shared, order);
    let first = price(
        std::array::from_fn(|i| Dual::<2>::variable(rates[i], i)),
        s,
        shared,
        order,
    );
    let second = price(
        std::array::from_fn(|i| Dual2::<2>::variable(rates[i], i)),
        s,
        shared,
        order,
    );
    let inactive = price(rates.map(Dual2::<2>::from_value), s, shared, order);
    for value in [first.val, second.val, inactive.val] {
        same_primal(value, scalar);
    }
    for i in 0..2 {
        close(first.d[i], second.d1[i], 2e-8, 2e-11);
        assert_eq!(inactive.d1[i], 0.0);
        assert_eq!(inactive.d2[i], [0.0; 2]);
    }
    for hessian in [false, true] {
        let _guard = if hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let vars: [TapeVar; 2] = TapeScope::with_active(|t| rates.map(|r| t.input(r)));
        let result = price(vars, s, shared, order);
        same_primal(result.val, scalar);
        let adjoint = TapeScope::gradient_from(result);
        for (i, &var) in vars.iter().enumerate() {
            close(adjoint.gradient(var), second.d1[i], 2e-8, 2e-11);
        }
        if hessian {
            let (value, gradient, hessian) =
                TapeScope::with_active(|t| t.value_grad_and_hessian(&result, &vars));
            same_primal(value, scalar);
            for i in 0..2 {
                close(gradient[i], second.d1[i], 2e-8, 2e-11);
                for j in 0..2 {
                    close(hessian[i][j], second.d2[i][j], 2e-6, 2e-10);
                    close(second.d2[i][j], second.d2[j][i], 2e-8, 2e-12);
                }
            }
        }
    }
    let common_first = price(rates.map(|r| Dual::<1>::variable(r, 0)), s, shared, order);
    let common_second = price(rates.map(|r| Dual2::<1>::variable(r, 0)), s, shared, order);
    let common_gradient = second.d1.iter().sum();
    let common_hessian = second.d2.iter().flatten().sum();
    same_primal(common_first.val, scalar);
    same_primal(common_second.val, scalar);
    close(common_first.d[0], common_gradient, 2e-8, 2e-11);
    close(common_second.d1[0], common_gradient, 2e-8, 2e-11);
    close(common_second.d2[0][0], common_hessian, 2e-6, 2e-10);
    {
        let _guard = TapeScope::guard_with_hessian();
        let shift = TapeScope::with_active(|t| t.input(0.0));
        let result = price(rates.map(|r| shift + r), s, shared, order);
        same_primal(result.val, scalar);
        close(
            TapeScope::gradient_from(result).gradient(shift),
            common_gradient,
            2e-8,
            2e-11,
        );
        let (value, gradient, hessian) =
            TapeScope::with_active(|t| t.value_grad_and_hessian(&result, &[shift]));
        same_primal(value, scalar);
        close(gradient[0], common_gradient, 2e-8, 2e-11);
        close(hessian[0][0], common_hessian, 2e-6, 2e-10);
    }
    // FD checks use a smaller grid; all backend invariance checks above retain (7, order).
    let fd_engine = G2ppBermudanSwaptionEngine::new(3, order.min(3));
    let fd_second = price_on_grid(
        std::array::from_fn(|i| Dual2::<2>::variable(rates[i], i)),
        s,
        shared,
        fd_engine,
    );
    let h = 2e-6;
    for j in 0..2 {
        let mut up = rates;
        let mut down = rates;
        up[j] += h;
        down[j] -= h;
        close(
            (price_on_grid(up, s, shared, fd_engine) - price_on_grid(down, s, shared, fd_engine))
                / (2.0 * h),
            fd_second.d1[j],
            0.002,
            2e-7,
        );
        let up = price_on_grid(
            std::array::from_fn(|i| Dual::<2>::variable(up[i], i)),
            s,
            shared,
            fd_engine,
        );
        let down = price_on_grid(
            std::array::from_fn(|i| Dual::<2>::variable(down[i], i)),
            s,
            shared,
            fd_engine,
        );
        for i in 0..2 {
            close(
                (up.d[i] - down.d[i]) / (2.0 * h),
                fd_second.d2[i][j],
                0.02,
                2e-6,
            );
        }
    }
    second
}

fn check_contract(
    multi: bool,
    shared: bool,
    forward: f64,
    payer: bool,
    settlement: SwaptionSettlement,
) {
    let mut s = swap(multi);
    s.is_payer = payer;
    s.settlement = settlement;
    let rates = [0.03, forward];
    let jet = check_backends(rates, &s, shared, 5);
    if shared {
        assert_eq!(jet.d1[1], 0.0);
        assert_eq!(jet.d2[1], [0.0; 2]);
    } else {
        assert!(jet.d1.iter().all(|d| d.abs() > 1.0));
        assert!(jet.d2[0][1].abs() > 1.0);
    }
    if forward == rates[0] {
        let common = price([Dual2::<1>::variable(rates[0], 0); 2], &s, true, 5);
        same_primal(jet.val, common.val);
        same_primal(price(rates, &s, true, 5), price(rates, &s, false, 5));
        close(jet.d1.iter().sum(), common.d1[0], 2e-8, 2e-11);
        close(jet.d2.iter().flatten().sum(), common.d2[0][0], 2e-6, 2e-10);
    }
    if !multi {
        let date = Date::from_ymd(2025, 1, 1).unwrap();
        let ois = FlatForwardCurve::new(date, rates[0]);
        let fwd = FlatForwardCurve::new(date, rates[1]);
        let european = if shared {
            model().swaption_price(&ois, &european(&s), 5)
        } else {
            model().swaption_price_dual_curve(&ois, &fwd, &european(&s), 5)
        };
        same_primal(jet.val, european);
    }
}

// One contract per test keeps the full forward/reverse Hessian checks fast.
macro_rules! contract_cases {
    ($name:ident, $multi:expr, $shared:expr, $forward:expr) => {
        mod $name {
            use super::*;

            #[test]
            fn payer_physical() {
                check_contract(
                    $multi,
                    $shared,
                    $forward,
                    true,
                    SwaptionSettlement::Physical,
                );
            }
            #[test]
            fn receiver_physical() {
                check_contract(
                    $multi,
                    $shared,
                    $forward,
                    false,
                    SwaptionSettlement::Physical,
                );
            }
            #[test]
            fn payer_cash() {
                check_contract(
                    $multi,
                    $shared,
                    $forward,
                    true,
                    SwaptionSettlement::CashParYield,
                );
            }
            #[test]
            fn receiver_cash() {
                check_contract(
                    $multi,
                    $shared,
                    $forward,
                    false,
                    SwaptionSettlement::CashParYield,
                );
            }
        }
    };
}

contract_cases!(single_shared, false, true, 0.03);
contract_cases!(single_equal, false, false, 0.03);
contract_cases!(single_positive_basis, false, false, 0.035);
contract_cases!(single_negative_basis, false, false, 0.025);
contract_cases!(multi_shared, true, true, 0.03);
contract_cases!(multi_equal, true, false, 0.03);
contract_cases!(multi_positive_basis, true, false, 0.035);
contract_cases!(multi_negative_basis, true, false, 0.025);

fn b(k: f64, t: f64) -> f64 {
    -(-k * t).exp_m1() / k
}

// Independent Black exchange-option formula for a single swap period.
fn one_period_oracle<T: Real>(rates: [T; 2], s: &BermudanSwaption) -> T {
    let (t, t0, t1) = (s.exercise_times[0], s.swap_times[0], s.swap_times[1]);
    let ba = b(0.1, t1 - t) - b(0.1, t0 - t);
    let bb = b(0.3, t1 - t) - b(0.3, t0 - t);
    let variance = ba * ba * 0.01_f64.powi(2) * b(0.2, t) + bb * bb * 0.015_f64.powi(2) * b(0.6, t)
        - 1.5 * ba * bb * 0.01 * 0.015 * b(0.4, t);
    let vol = variance.sqrt();
    let start = ((rates[1] - rates[0]) * (t1 - t0) - rates[0] * t0).exp();
    let end = (-rates[0] * t1).exp() * (1.0 + s.strike * (t1 - t0));
    let h = (start / end).ln() / vol + 0.5 * vol;
    let sign = if s.is_payer { 1.0 } else { -1.0 };
    (start * (h * sign).norm_cdf() - end * ((h - vol) * sign).norm_cdf()) * (sign * s.notional)
}

#[test]
fn deferred_start_matches_exchange_option_jets() {
    let mut s = swap(false);
    s.swap_times = vec![1.5, 3.0];
    for payer in [true, false] {
        s.is_payer = payer;
        let rates = [0.03, 0.035];
        check_backends(rates, &s, false, 5);
        let jet = price(
            std::array::from_fn(|i| Dual2::<2>::variable(rates[i], i)),
            &s,
            false,
            20,
        );
        let _guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|t| rates.map(|r| t.input(r)));
        let result = price(vars, &s, false, 20);
        let (value, gradient, hessian) =
            TapeScope::with_active(|t| t.value_grad_and_hessian(&result, &vars));
        same_primal(value, jet.val);
        let expected = one_period_oracle(
            [Dual2::<2>::variable(0.03, 0), Dual2::variable(0.035, 1)],
            &s,
        );
        close(jet.val, expected.val, 0.001, 0.0);
        for i in 0..2 {
            close(jet.d1[i], expected.d1[i], 0.01, 2e-7);
            close(gradient[i], expected.d1[i], 0.01, 2e-7);
            for j in 0..2 {
                close(jet.d2[i][j], expected.d2[i][j], 0.1, 2e-6);
                close(hessian[i][j], expected.d2[i][j], 0.1, 2e-6);
            }
        }
    }
}

static NORMAL_RULE_64: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
// The near-the-money payoff kinks need the finer rule to retain the price tolerance.
static NORMAL_RULE_256: OnceLock<Vec<(f64, f64)>> = OnceLock::new();

fn normal_rule(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut z = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
            for _ in 0..16 {
                let (mut p0, mut p1) = (1.0, z);
                for k in 2..=n {
                    (p0, p1) = (
                        p1,
                        ((2 * k - 1) as f64 * z * p1 - (k - 1) as f64 * p0) / k as f64,
                    );
                }
                dp = n as f64 * (z * p1 - p0) / (z * z - 1.0);
                let step = p1 / dp;
                z -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (
                8.5 * z,
                17.0 / ((1.0 - z * z) * dp * dp) * (-36.125 * z * z).exp()
                    / std::f64::consts::TAU.sqrt(),
            )
        })
        .collect()
}

// Direct 2D Gaussian expectation of the floating-minus-fixed cashflows;
// no coupon regrouping, exercise-boundary solve, or conditional CDF.
fn quadrature_oracle(rates: [f64; 2], s: &BermudanSwaption, rule: &[(f64, f64)]) -> f64 {
    let m = model::<f64>();
    let ois = FlatForwardCurve::new(Date(0), rates[0]);
    let t = s.exercise_times[0];
    let sx = 0.01 * b(0.2, t).sqrt();
    let sy = 0.015 * b(0.6, t).sqrt();
    let corr = -0.75 * 0.01 * 0.015 * b(0.4, t) / (sx * sy);
    let orthogonal = (1.0 - corr * corr).sqrt();
    let mx =
        -(0.0001 * b(0.1, t).powi(2) * 0.5 - 0.75 * 0.01 * 0.015 * (b(0.1, t) - b(0.4, t)) / 0.3);
    let my =
        -(0.000225 * b(0.3, t).powi(2) * 0.5 - 0.75 * 0.01 * 0.015 * (b(0.3, t) - b(0.4, t)) / 0.1);
    let bonds: Vec<_> = s
        .swap_times
        .iter()
        .map(|&u| (m.a_factor(&ois, t, u), b(0.1, u - t), b(0.3, u - t)))
        .collect();
    let periods: Vec<_> = s
        .swap_times
        .windows(2)
        .map(|w| {
            let tau = w[1] - w[0];
            (((rates[1] - rates[0]) * tau).exp(), s.strike * tau)
        })
        .collect();
    let mut integral = 0.0;
    let mut compensation = 0.0;
    let sign = if s.is_payer { 1.0 } else { -1.0 };
    for &(z, wx) in rule {
        let x = mx + sx * z;
        for &(u, wy) in rule {
            let y = my + sy * (corr * z + orthogonal * u);
            let bond = |i: usize| {
                let (a, ba, bb) = bonds[i];
                a * (-ba * x - bb * y).exp()
            };
            let mut p0 = bond(0);
            let mut payoff = 0.0;
            for (i, &(ratio, coupon)) in periods.iter().enumerate() {
                let p1 = bond(i + 1);
                payoff += ratio * p0 - p1 - coupon * p1;
                p0 = p1;
            }
            let term = (sign * payoff).max(0.0) * wx * wy - compensation;
            let next = integral + term;
            compensation = (next - integral) - term;
            integral = next;
        }
    }
    s.notional * (-rates[0] * t).exp() * integral
}

#[test]
fn dual_curve_europeans_match_high_order_gaussian_quadrature() {
    let mut s = swap(false);
    let rule = NORMAL_RULE_256.get_or_init(|| normal_rule(256));
    for rates in [[0.03, 0.03], [0.03, 0.035]] {
        for payer in [true, false] {
            s.is_payer = payer;
            close(
                price(rates, &s, false, 32),
                quadrature_oracle(rates, &s, rule),
                0.5,
                0.0,
            );
        }
    }
}

#[test]
fn deferred_multi_coupon_matches_high_order_gaussian_quadrature() {
    let mut s = swap(false);
    s.swap_times = vec![1.5, 2.25, 3.5];
    let rule = NORMAL_RULE_256.get_or_init(|| normal_rule(256));
    for payer in [true, false] {
        s.is_payer = payer;
        close(
            price([0.03, 0.035], &s, false, 32),
            quadrature_oracle([0.03, 0.035], &s, rule),
            0.5,
            0.0,
        );
    }
}

#[test]
fn negative_coupon_fallback_matches_exact_payoff() {
    let s = swap(false);
    // 1 + K*tau - exp((r_fwd-r_ois)*tau) < 0 for the first coupon.
    let rates = [0.03, 0.07];
    let rule = NORMAL_RULE_64.get_or_init(|| normal_rule(64));
    close(
        price(rates, &s, false, 32),
        quadrature_oracle(rates, &s, rule),
        0.5,
        0.0,
    );
    check_backends(rates, &s, false, 5);
}

#[test]
fn zero_coupon_boundary_keeps_the_outer_quadrature_rule() {
    let s = swap(false);
    let forward = 0.03 + (1.0 + s.strike).ln();
    let below = price([0.03, forward - 1e-10], &s, false, 5);
    let above = price([0.03, forward + 1e-10], &s, false, 5);
    close(above, below, 0.002, 0.0);
}
