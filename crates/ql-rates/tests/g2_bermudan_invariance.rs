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

#[test]
fn a_bond_pays_exactly_one_at_maturity() {
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    assert_eq!(model().a_factor(&curve, 0.25, 0.25), 1.0);
    let curve = FlatForwardCurve::new(Date(0), Dual::<1>::variable(0.03, 0));
    let active = model().a_factor(&curve, 0.25, 0.25);
    assert_eq!(active.val, 1.0);
    assert_eq!(active.d[0], 0.0);
}

#[test]
fn short_positions_preserve_the_holders_exercise_policy() {
    let rates = [Dual::<1>::variable(0.02, 0), Dual::from_value(0.026)];
    for multi in [false, true] {
        let mut s = swap(multi);
        let long = price(rates, &s, false, 7);
        s.notional = -s.notional;
        let short = price(rates, &s, false, 7);
        assert!(long.val > 0.);
        assert_eq!(long.val, -short.val);
        assert_eq!(long.d[0], -short.d[0]);
    }
}

#[test]
fn exercise_requires_live_coupons_and_cannot_reduce_the_holders_value() {
    let rates = [0.01, 0.06];
    let mut s = BermudanSwaption {
        strike: 0.10,
        exercise_times: vec![1., 2., 3.],
        swap_times: vec![1., 2., 3., 5., 8.],
        is_payer: false,
        ..swap(true)
    };
    let pv = |s: &BermudanSwaption| {
        price_on_grid(rates, s, false, G2ppBermudanSwaptionEngine::new(15, 32))
    };
    let multi = pv(&s);
    for t in [1., 2., 3.] {
        s.exercise_times = vec![t];
        assert!(multi >= pv(&s));
    }
    s.exercise_times = vec![3., -1., 2., 8., 1., 2.];
    same_primal(pv(&s), multi);
    s.exercise_times = vec![-1., 8.];
    assert_eq!(pv(&s), 0.);
    s.exercise_times = vec![f64::NAN];
    assert!(pv(&s).is_nan());
}

#[test]
fn immediate_and_deterministic_exercise_use_the_contractual_annuity() {
    let ois = FlatForwardCurve::new(Date(0), 0.01);
    let fwd = FlatForwardCurve::new(Date(0), 0.08);
    let engine = G2ppBermudanSwaptionEngine::new(7, 5);
    let zero = G2PlusPlus {
        sigma: 0.,
        eta: 0.,
        ..model()
    };
    for settlement in [
        SwaptionSettlement::Physical,
        SwaptionSettlement::CashParYield,
    ] {
        let mut s = BermudanSwaption {
            settlement,
            exercise_times: vec![0.],
            swap_times: vec![1., 2., 3., 5., 8.],
            ..swap(false)
        };
        let expected = european(&s).price_bachelier(&ois, &fwd, 0.);
        close(
            engine.price_dual_curve(&model(), &ois, &fwd, &s),
            expected,
            1e-8,
            0.,
        );
        s.exercise_times = vec![1., 2., 3.];
        close(
            engine.price_dual_curve(&zero, &ois, &fwd, &s),
            expected,
            1e-8,
            0.,
        );
        s.exercise_times = vec![-1.];
        assert_eq!(engine.price_dual_curve(&zero, &ois, &fwd, &s), 0.);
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

#[test]
fn earlier_physical_elections_do_not_add_value_for_the_same_deferred_swap() {
    let rates = [0.03, 0.035];
    let mut s = swap(false);
    s.swap_times = vec![1.5, 3.0];
    for payer in [true, false] {
        s.is_payer = payer;
        s.exercise_times = vec![1.];
        let v = price(rates, &s, false, 5);
        close(v, one_period_oracle(rates, &s), 0.001, 0.);
        s.exercise_times = vec![0., 0.25, 0.75, 1.];
        same_primal(price(rates, &s, false, 5), v);
    }
}

#[test]
fn either_single_factor_reduces_to_the_same_bond_option() {
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let mut s = swap(false);
    s.swap_times = vec![1., 3.];
    s.strike = 0.03;
    let scale = 1. + s.strike * 2.;
    let m = G2PlusPlus { eta: 0., ..model() };
    let swapped = G2PlusPlus {
        a: m.b,
        b: m.a,
        sigma: m.eta,
        eta: m.sigma,
        rho: m.rho,
    };
    for payer in [true, false] {
        s.is_payer = payer;
        let expected =
            s.notional * scale * m.discount_bond_option(&curve, !payer, 1. / scale, 1., 3.);
        let engine = G2ppBermudanSwaptionEngine::default();
        for model in [m, swapped] {
            close(engine.price(&model, &curve, &s), expected, 0.001, 0.);
        }
    }
}

#[test]
fn inactive_factor_preserves_price_and_the_one_sided_volatility_risk() {
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date(0), c(0.03));
    let engine = G2ppBermudanSwaptionEngine::default();
    for exercises in [1, 2, 3] {
        let s = BermudanSwaption {
            strike: 0.03_f64.exp_m1(),
            exercise_times: (1..=exercises).map(|d| d as f64).collect(),
            swap_times: (1..=3.max(exercises + 1)).map(|d| d as f64).collect(),
            ..swap(false)
        };
        let price = |sigma, rho| {
            let m = G2PlusPlus {
                sigma: Dual2::variable(sigma, 0),
                eta: c(0.01),
                rho: c(rho),
                ..model()
            };
            engine.price(&m, &curve, &s)
        };
        let h = 1e-7;
        let v = price(0., -0.8);
        let up = price(h, -0.8);
        let up2 = price(2. * h, -0.8);
        close(v.val, price(0., 0.).val, 1e-8, 0.);
        let fd = |x: f64, y: f64, z: f64| (4. * (y - x) - (z - x)) / (2. * h);
        close(v.d1[0], fd(v.val, up.val, up2.val), 0., 1e-6);
        close(v.d2[0][0], fd(v.d1[0], up.d1[0], up2.d1[0]), 0., 1e-6);
    }
}

#[test]
fn bermudan_price_and_risk_are_invariant_to_factor_labels() {
    let c = Dual2::<2>::from_value;
    let m = G2PlusPlus {
        a: c(0.01),
        b: c(0.12),
        sigma: Dual2::variable(0.01, 0),
        eta: Dual2::variable(0.015, 1),
        rho: c(0.25),
    };
    let flipped = G2PlusPlus {
        a: m.b,
        b: m.a,
        sigma: m.eta,
        eta: m.sigma,
        ..m
    };
    let curve = FlatForwardCurve::new(Date(0), c(0.03));
    let engine = G2ppBermudanSwaptionEngine::default();
    for settlement in [
        SwaptionSettlement::Physical,
        SwaptionSettlement::CashParYield,
    ] {
        for coupons in [2, 4] {
            let s = BermudanSwaption {
                strike: 0.025,
                settlement,
                swap_times: (1..=coupons + 1).map(|d| d as f64).collect(),
                ..swap(true)
            };
            let a = engine.price(&m, &curve, &s);
            let b = engine.price(&flipped, &curve, &s);
            same_primal(a.val, b.val);
            assert_eq!(a.d1, b.d1);
            assert_eq!(a.d2, b.d2);
        }
    }
}

#[test]
fn opposing_factors_preserve_small_positive_bond_variances() {
    // Decimal evaluation of the integrated square of the loading difference.
    for (a, b, t, tau, vol, variance) in [
        (
            0.1,
            0.10000001,
            2.,
            0.25,
            3.817171991554518e-11,
            1.2841267013230078e-20,
        ),
        (
            0.25,
            0.25000001,
            0.1,
            1.,
            1.463362290016132e-11,
            4.86319664479359e-27,
        ),
        (
            0.1,
            0.100000000001,
            1.,
            1.,
            9.211521888753496e-15,
            4.476690844970744e-30,
        ),
    ] {
        let m = G2PlusPlus {
            a,
            b,
            sigma: 0.01,
            eta: 0.01,
            rho: -1.,
        };
        close(m.sigma_p(t, t + tau), vol, 0., 1e-11);
        close(m.v_fn(t), variance, 0., 1e-11);
        let curve = FlatForwardCurve::new(Date(0), 0.03);
        let price = m.discount_bond_option(&curve, true, (-0.03 * tau).exp(), t, t + tau);
        assert!(price.is_finite() && price > 0.);
    }
}

#[test]
fn opposing_factors_preserve_bond_volatility_curvature() {
    let c = Dual2::<2>::from_value;
    let m = G2PlusPlus {
        a: Dual2::variable(0.01, 0),
        b: Dual2::variable(0.010000000001, 1),
        sigma: c(0.01),
        eta: c(0.01),
        rho: c(-1.),
    };
    let v = m.sigma_p(10., 40.);
    close(v.d1[0], -15.060398625873114, 1e-12, 0.);
    close(v.d2[0][0], 357.9261582380107, 1e-11, 0.);
    close(v.d2[0][1], 1.8893708185152894e-11, 1e-12, 0.);
    close(v.d2[1][0], v.d2[0][1], 1e-12, 0.);
}

#[test]
fn nearly_opposing_factors_retain_two_coupon_swaption_curvature() {
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(Date(0), c(0.03));
    let s = BermudanSwaption {
        strike: 0.03_f64.exp_m1(),
        ..swap(false)
    };
    let price = |b| {
        let m = G2PlusPlus {
            a: c(0.1),
            b: Dual2::variable(b, 0),
            sigma: c(0.01),
            eta: c(0.01),
            rho: c(-1.),
        };
        G2ppBermudanSwaptionEngine::default().price(&m, &curve, &s)
    };
    let b = 0.100001;
    let h = 1e-7;
    let v = price(b);
    let fd = (price(b + h).d1[0] - price(b - h).d1[0]) / (2. * h);
    assert!(v.val > 0. && v.all_lanes_finite());
    close(v.d2[0][0], fd, 0., 1e-4);
}

#[test]
fn highly_correlated_european_reduces_to_a_bond_option() {
    let m = G2PlusPlus {
        a: 0.01,
        b: 0.12,
        rho: 0.999,
        ..model()
    };
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let engine = G2ppBermudanSwaptionEngine::default();
    let strike = 0.03_f64.exp_m1();
    for settlement in [
        SwaptionSettlement::CashParYield,
        SwaptionSettlement::Physical,
    ] {
        for is_payer in [true, false] {
            let s = BermudanSwaption {
                strike,
                settlement,
                is_payer,
                swap_times: vec![1., 2.],
                ..swap(false)
            };
            let expected = s.notional
                * (1. + strike)
                * m.discount_bond_option(&curve, !is_payer, 1. / (1. + strike), 1., 2.);
            close(engine.price(&m, &curve, &s), expected, 1e-8, 0.);
        }
    }
}

#[test]
fn equal_reversions_preserve_the_single_factor_limit() {
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let engine = G2ppBermudanSwaptionEngine::default();
    for (rho, eta) in [
        (-1., 0.01),
        (-1., 0.015),
        (-0.999_999, 0.01),
        (0.25, 0.015),
        (1., 0.015),
    ] {
        let m = G2PlusPlus {
            a: 0.1,
            b: 0.1,
            sigma: 0.01,
            eta,
            rho,
        };
        let one = G2PlusPlus {
            sigma: ((m.sigma - eta).powi(2) + 2. * m.sigma * eta * (1. + rho)).sqrt(),
            eta: 0.,
            rho: 0.,
            ..m
        };
        for multi in [false, true] {
            let s = BermudanSwaption {
                strike: 0.03_f64.exp_m1(),
                ..swap(multi)
            };
            let actual = engine.price(&m, &curve, &s);
            close(actual, engine.price(&one, &curve, &s), 1e-8, 0.);
            if one.sigma == 0. {
                close(actual, 0., 1e-8, 0.);
            }
        }
    }
}

#[test]
fn equal_reversions_preserve_both_mean_reversion_and_rate_sensitivities() {
    let variable = Dual::<6>::variable;
    let d = FlatForwardCurve::new(Date(0), variable(0.03, 0));
    let s = BermudanSwaption {
        swap_times: vec![1., 3.],
        ..swap(false)
    };
    let scale = 1. + s.strike * 2.;
    for rho in [-1., -0.75, 0.25, 1.] {
        let m = G2PlusPlus {
            a: variable(0.1, 1),
            b: variable(0.1, 2),
            sigma: variable(0.01, 3),
            eta: variable(0.015, 4),
            rho: variable(rho, 5),
        };
        let expected = m.discount_bond_option(&d, false, 1. / scale, 1., 3.) * (s.notional * scale);
        let engine = G2ppBermudanSwaptionEngine::default();
        let actual = engine.price(&m, &d, &s);
        let scalar = G2PlusPlus {
            a: 0.1,
            b: 0.1,
            sigma: 0.01,
            eta: 0.015,
            rho,
        };
        let curve = FlatForwardCurve::new(Date(0), 0.03);
        same_primal(actual.val, engine.price(&scalar, &curve, &s));
        close(actual.val, expected.val, 1e-3, 0.);
        for (x, y) in actual.d.into_iter().zip(expected.d) {
            close(x, y, 1e-5, 1e-7);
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
fn quadrature_oracle(
    m: G2PlusPlus<f64>,
    rates: [f64; 2],
    s: &BermudanSwaption,
    rule: &[(f64, f64)],
) -> f64 {
    let ois = FlatForwardCurve::new(Date(0), rates[0]);
    let t = s.exercise_times[0];
    let sx = m.sigma * b(2. * m.a, t).sqrt();
    let sy = m.eta * b(2. * m.b, t).sqrt();
    let cov = m.rho * m.sigma * m.eta;
    let cross = b(m.a + m.b, t);
    let corr = cov * cross / (sx * sy);
    let orthogonal = (1.0 - corr * corr).sqrt();
    let mx = -0.5 * (m.sigma * b(m.a, t)).powi(2) - cov * (b(m.a, t) - cross) / m.b;
    let my = -0.5 * (m.eta * b(m.b, t)).powi(2) - cov * (b(m.b, t) - cross) / m.a;
    let bonds: Vec<_> = s
        .swap_times
        .iter()
        .map(|&u| (m.a_factor(&ois, t, u), b(m.a, u - t), b(m.b, u - t)))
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
    // At the first exercise the last one-period swaption is an exchange
    // option on two bonds. Its exact continuation needs no state grid.
    let last_vol = (s.exercise_times.len() == 2).then(|| {
        assert_eq!(s.swap_times.len(), 3);
        assert_eq!(s.exercise_times[1], s.swap_times[1]);
        m.sigma_p(s.swap_times[1] - t, s.swap_times[2] - t)
    });
    for &(z, wx) in rule {
        let x = mx + sx * z;
        for &(u, wy) in rule {
            let y = my + sy * (corr * z + orthogonal * u);
            let bond = |i: usize| {
                let (a, ba, bb) = bonds[i];
                a * (-ba * x - bb * y).exp()
            };
            let start = bond(0);
            let mut p0 = start;
            let mut payoff = 0.0;
            let mut annuity = 0.0;
            for (i, &(ratio, coupon)) in periods.iter().enumerate() {
                let p1 = bond(i + 1);
                payoff += ratio * p0 - p1 - coupon * p1;
                annuity += p1 * (s.swap_times[i + 1] - s.swap_times[i]);
                p0 = p1;
            }
            if s.settlement == SwaptionSettlement::CashParYield {
                let spread = payoff / annuity;
                let mut discount = start;
                payoff = 0.;
                for w in s.swap_times.windows(2) {
                    let tau = w[1] - w[0];
                    discount /= 1. + (spread + s.strike) * tau;
                    payoff += discount * tau * spread;
                }
            }
            let continuation = last_vol.map_or(0., |vol| {
                let (basis, coupon) = periods[1];
                let value = ql_vol::black76_undiscounted(
                    basis * bond(1),
                    (1. + coupon) * bond(2),
                    vol,
                    1.,
                    s.is_payer,
                );
                match s.settlement {
                    SwaptionSettlement::Physical => value,
                    SwaptionSettlement::CashParYield => value / basis,
                }
            });
            let term = (sign * payoff).max(continuation) * wx * wy - compensation;
            let next = integral + term;
            compensation = (next - integral) - term;
            integral = next;
        }
    }
    s.notional * (-rates[0] * t).exp() * integral
}

#[test]
fn longer_exercise_schedules_recover_hull_white_price_delta_and_gamma() {
    use ql_models::HullWhite1F;
    use ql_rates::Fd1dHullWhiteBermudanEngine;

    // Independent factors with a common reversion combine into a single
    // 1.5% driver. The finite-difference engine uses a different rollback.
    let c = Dual2::<1>::from_value;
    let g2 = G2PlusPlus {
        a: c(0.1),
        b: c(0.1),
        sigma: c(0.009),
        eta: c(0.012),
        rho: c(0.),
    };
    let hw = HullWhite1F {
        a: 0.1,
        sigma: 0.015,
    };
    let fd = Fd1dHullWhiteBermudanEngine {
        state_points: 401,
        time_steps: 400,
    };
    let curve = FlatForwardCurve::new(Date(0), Dual2::variable(0.03, 0));
    for (count, end, settlement) in [
        (2, 3, SwaptionSettlement::Physical),
        (4, 7, SwaptionSettlement::Physical),
        (10, 11, SwaptionSettlement::CashParYield),
    ] {
        let s = BermudanSwaption {
            notional: 1.,
            strike: 0.03,
            exercise_times: (1..=count).map(f64::from).collect(),
            swap_times: (1..=end).map(f64::from).collect(),
            settlement,
            ..swap(false)
        };
        let value = G2ppBermudanSwaptionEngine::default().price(&g2, &curve, &s);
        let reference = |r| fd.price_single_curve(&hw, &FlatForwardCurve::new(Date(0), r), &s);
        let h = 0.002;
        let (down, mid, up) = (reference(0.03 - h), reference(0.03), reference(0.03 + h));
        close(value.val, mid, 1e-5, 0.);
        close(value.d1[0], (up - down) / (2. * h), 0.003, 0.);
        close(value.d2[0][0], (up - 2. * mid + down) / (h * h), 0., 0.01);
    }
}

#[test]
fn multiple_rollbacks_keep_the_same_price_when_both_factors_are_seeded() {
    let s = BermudanSwaption {
        exercise_times: vec![1., 2., 3.],
        swap_times: vec![1., 2., 3., 4.],
        strike: 0.03,
        ..swap(true)
    };
    for grid in [3, 7, 21] {
        let engine = G2ppBermudanSwaptionEngine::new(grid, 7);
        let plain = engine.price(&model(), &FlatForwardCurve::new(Date(0), 0.03), &s);
        let m = G2PlusPlus {
            sigma: Dual2::<2>::variable(0.01, 0),
            eta: Dual2::variable(0.015, 1),
            ..model()
        };
        let jet = engine.price(
            &m,
            &FlatForwardCurve::new(Date(0), Dual2::from_value(0.03)),
            &s,
        );
        same_primal(jet.val, plain);
        assert!(jet.all_lanes_finite());
    }
}

#[test]
fn first_exercise_compares_intrinsic_to_the_last_bond_option() {
    let rates = [0.03, 0.03];
    let rule = NORMAL_RULE_256.get_or_init(|| normal_rule(256));
    for settlement in [
        SwaptionSettlement::Physical,
        SwaptionSettlement::CashParYield,
    ] {
        let s = BermudanSwaption {
            strike: 0.035,
            settlement,
            ..swap(true)
        };
        let actual = price_on_grid(rates, &s, false, G2ppBermudanSwaptionEngine::default());
        close(actual, quadrature_oracle(model(), rates, &s, rule), 35., 0.);
    }
}

#[test]
fn nearly_cancelling_factors_keep_the_exercise_value_small() {
    let m = G2PlusPlus {
        a: 0.1,
        b: 0.100001,
        sigma: 0.01,
        eta: 0.01,
        rho: -0.999999,
    };
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let s = BermudanSwaption {
        strike: 0.03_f64.exp_m1(),
        ..swap(true)
    };
    let rule = NORMAL_RULE_256.get_or_init(|| normal_rule(256));
    let expected = quadrature_oracle(m, [0.03; 2], &s, rule);
    let actual = G2ppBermudanSwaptionEngine::default().price(&m, &curve, &s);
    close(actual, expected, 0.3, 0.);
}

#[test]
fn cash_settlement_matches_discounted_par_payments() {
    let s = BermudanSwaption {
        settlement: SwaptionSettlement::CashParYield,
        swap_times: vec![1.5, 2.25, 3.5],
        ..swap(false)
    };
    let rates = [0.01, 0.08];
    let rule = NORMAL_RULE_64.get_or_init(|| normal_rule(64));
    close(
        price(rates, &s, false, 32),
        quadrature_oracle(model(), rates, &s, rule),
        0.5,
        0.,
    );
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
                quadrature_oracle(model(), rates, &s, rule),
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
            quadrature_oracle(model(), [0.03, 0.035], &s, rule),
            0.5,
            0.0,
        );
    }
}

#[test]
fn highly_correlated_coupon_strip_matches_direct_gaussian_integration() {
    let m = G2PlusPlus {
        a: 0.1,
        b: 0.100001,
        rho: 0.999,
        ..model()
    };
    let curve = FlatForwardCurve::new(Date(0), 0.03);
    let rule = normal_rule(512);
    for settlement in [
        SwaptionSettlement::Physical,
        SwaptionSettlement::CashParYield,
    ] {
        let s = BermudanSwaption {
            is_payer: false,
            settlement,
            swap_times: (0..=5).map(|d| 1.5 + d as f64).collect(),
            ..swap(false)
        };
        let v = G2ppBermudanSwaptionEngine::default().price(&m, &curve, &s);
        close(v, quadrature_oracle(m, [0.03; 2], &s, &rule), 0.01, 0.);
    }
}

#[test]
fn negative_coupon_matches_exact_payoff() {
    let s = swap(false);
    // 1 + K*tau - exp((r_fwd-r_ois)*tau) < 0 for the first coupon.
    let rates = [0.03, 0.07];
    let rule = NORMAL_RULE_64.get_or_init(|| normal_rule(64));
    close(
        price(rates, &s, false, 32),
        quadrature_oracle(model(), rates, &s, rule),
        0.5,
        0.0,
    );
    check_backends(rates, &s, false, 5);
}

#[test]
fn negative_coupons_with_a_single_boundary_preserve_the_exercise_kink() {
    let rule = normal_rule(512);
    for settlement in [
        SwaptionSettlement::Physical,
        SwaptionSettlement::CashParYield,
    ] {
        let s = BermudanSwaption {
            strike: 0.,
            settlement,
            swap_times: (1..=6).map(|i| i as f64).collect(),
            ..swap(false)
        };
        let rates = [0., 0.005];
        close(
            price(rates, &s, false, 5),
            quadrature_oracle(model(), rates, &s, &rule),
            0.01,
            0.,
        );
    }
}

#[test]
fn overlapping_coupon_loadings_keep_the_direct_integration_fallback() {
    let s = BermudanSwaption {
        swap_times: vec![1., 2., 2.25, 4.25],
        ..swap(false)
    };
    // The two intermediate net coupons have opposite signs.
    check_backends([0.03, 0.0545], &s, false, 5);
}

#[test]
fn zero_coupon_boundary_keeps_the_outer_quadrature_rule() {
    let s = swap(false);
    let forward = 0.03 + (1.0 + s.strike).ln();
    let below = price([0.03, forward - 1e-10], &s, false, 5);
    let above = price([0.03, forward + 1e-10], &s, false, 5);
    close(above, below, 0.002, 0.0);
}

#[test]
fn gaussian_bond_levels_and_standard_deviations_keep_small_scales() {
    type D = Dual2<1>;
    let c = D::from_value;
    let m = G2PlusPlus {
        a: c(0.),
        b: c(0.3),
        sigma: D::variable(1e-200, 0),
        eta: c(0.),
        rho: c(0.),
    };
    let curve = FlatForwardCurve::new(Date(0), c(200. * 10_f64.ln()));
    let p = m.discount_bond(&curve, 0., 1., c(-720.), c(0.));
    assert!((p.val.ln() - (720. - 200. * 10_f64.ln())).abs() < 1e-13);
    let at_maturity = m.discount_bond(&curve, 2., 2., c(0.), c(0.));
    assert_eq!(at_maturity.into_parts(), c(1.).into_parts());
    for sd in [m.sigma_x(1.), m.sigma_p(1., 2.)] {
        assert!((sd.val / 1e-200 - 1.).abs() < 1e-14, "{sd:?}");
        assert!((sd.d1[0] - 1.).abs() < 1e-14);
    }
}

#[test]
fn inserting_zero_physical_coupons_preserves_bond_payoff_and_risk() {
    let mut option = european(&swap(false));
    option.notional = 1.;
    option.strike = 0.;
    let c = Dual2::<1>::from_value;
    let flat = FlatForwardCurve::new(Date(0), c(0.));
    for v in [1e-200, 1e-16, 0.01] {
        let m = G2PlusPlus {
            a: c(0.),
            sigma: Dual2::variable(v, 0),
            b: c(0.),
            eta: c(0.),
            rho: c(0.),
        };
        let pv = m.swaption_price(&flat, &option, 24);
        let bond = m.discount_bond_option(&flat, false, 1., 1., 3.);
        close(pv.val, bond.val, 0., 1e-12);
        close(pv.d1[0], bond.d1[0], 0., 1e-12);
    }
    let m = G2PlusPlus {
        a: c(0.),
        sigma: c(0.),
        b: c(0.),
        eta: c(0.),
        rho: c(0.),
    };
    for r in [-1e-20, 1e-20] {
        let curve = FlatForwardCurve::new(Date(0), Dual2::variable(r, 0));
        option.is_payer = r > 0.;
        let bond = m.discount_bond_option(&curve, !option.is_payer, 1., 1., 3.);
        close(bond.val, 2. * r.abs(), 0., 1e-14);
        for dates in [vec![1., 2., 3.], vec![1., 3.]] {
            option.swap_times = dates;
            let pv = m.swaption_price(&curve, &option, 24);
            close(pv.val, bond.val, 0., 1e-14);
            close(pv.d1[0], 2. * r.signum(), 0., 1e-14);
            close(pv.d2[0][0], -8. * r.signum(), 0., 1e-14);
        }
    }
    let curve = FlatForwardCurve::new(Date(0), 730.);
    let option = EuropeanSwaption {
        expiry: 0.,
        swap_times: vec![0., 1.],
        is_payer: true,
        ..option
    };
    assert_eq!(model().swaption_price(&curve, &option, 24), 1.);
}

#[test]
fn physical_g2_integrates_signed_coupons_when_the_factors_almost_cancel() {
    let h = 1e-12;
    let m = G2PlusPlus {
        a: 0.,
        sigma: 0.01 / h,
        b: h,
        eta: 0.01 / h,
        rho: -1.,
    };
    let c = FlatForwardCurve::new(Date(0), 0.);
    let mut s = european(&swap(false));
    s.swap_times = vec![1., 2., 3., 4., 5.];
    s.notional = 1.;
    for k in [0.01, -0.01] {
        s.strike = k;
        s.is_payer = true;
        let p = m.swaption_price(&c, &s, 40);
        s.is_payer = false;
        let q = m.swaption_price(&c, &s, 40);
        close(p - q, -4. * k, 1e-14, 0.);
        let y = ql_rates::price_brigo_mercurio_g2_twist_and_swaption(
            &ql_rates::BrigoMercurioG2TwistSwaptionSpec {
                a: m.a,
                b: m.b,
                sigma: m.sigma,
                eta: m.eta,
                rho: m.rho,
                flat_zero_rate: 0.,
                option_expiry: 1.,
                swap_payment_times: s.swap_times.clone(),
                fixed_strike: k,
                notional: 1.,
            },
        );
        close(p, y.payer_swaption_pv, 1e-12, 0.);
    }
}
