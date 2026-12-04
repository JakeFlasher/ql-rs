#![allow(dead_code)]

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

pub fn assert_rel_close(actual: f64, expected: f64, tol: f64) {
    assert!(actual.is_finite(), "{actual:?} != {expected:?}");
    assert!(
        (actual / expected - 1.0).abs() < tol,
        "{actual:e} != {expected:e}"
    );
}

#[derive(Clone, Copy)]
pub enum Jet1dExpect {
    Unseeded,
    Exact { d1: f64, d2: f64 },
    RelClose { d1: f64, d2: f64, tol: f64 },
    RelCloseZeroD2 { d1: f64, tol: f64 },
    SelfConsistent { tol: f64 },
}

pub fn eval_tape_1d(
    x0: f64,
    seeded: bool,
    eval: impl FnOnce(TapeVar<f64>) -> TapeVar<f64>,
) -> (f64, Option<(f64, f64)>) {
    let guard = TapeScope::guard_with_hessian();
    let x = if seeded {
        TapeScope::with_active(|t| t.input(x0))
    } else {
        TapeVar::from_f64(x0)
    };
    let out = eval(x);
    let mut tape = guard.stop().unwrap();
    let derivs = seeded.then(|| {
        let (_, g, h) = tape.value_grad_and_hessian(&out, &[x]);
        (g[0], h[0][0])
    });
    tape.clear();
    (out.val, derivs)
}

pub fn eval_tape_nd<const N: usize>(
    xs: [f64; N],
    eval: impl FnOnce([TapeVar<f64>; N]) -> TapeVar<f64>,
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| std::array::from_fn(|i| t.input(xs[i])));
    let out = eval(inputs);
    let mut tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&out, &inputs);
    tape.clear();
    (out.val, g, h)
}

pub fn assert_jet2_and_tape_parity_1d<F0, F1, F2, Ft>(
    x0: f64,
    expect: Jet1dExpect,
    (eval_f64, eval_d1, eval_d2, eval_tv): (F0, F1, F2, Ft),
) -> (f64, Dual2<1>)
where
    F0: FnOnce(f64) -> f64,
    F1: FnOnce(Dual<1>) -> Dual<1>,
    F2: FnOnce(Dual2<1>) -> Dual2<1>,
    Ft: FnOnce(TapeVar<f64>) -> TapeVar<f64>,
{
    let seeded = !matches!(expect, Jet1dExpect::Unseeded);
    let scalar = eval_f64(x0);
    let d_in = if seeded {
        Dual::<1>::variable(x0, 0)
    } else {
        Dual::from_value(x0)
    };
    let dd_in = if seeded {
        Dual2::<1>::variable(x0, 0)
    } else {
        Dual2::from_value(x0)
    };
    let d = eval_d1(d_in);
    let dd = eval_d2(dd_in);
    assert_eq!(d.val.to_bits(), scalar.to_bits());
    assert_eq!(dd.val.to_bits(), scalar.to_bits());

    let (tv_val, tv_gh) = eval_tape_1d(x0, seeded, eval_tv);
    assert_eq!(tv_val.to_bits(), scalar.to_bits());

    match expect {
        Jet1dExpect::Unseeded => {
            assert_eq!(dd.d2[0][0], 0.0);
        }
        Jet1dExpect::Exact { d1, d2 } => {
            let (g, h) = tv_gh.unwrap();
            assert_eq!(d.d[0], d1);
            assert_eq!(dd.d1[0], d1);
            assert_eq!(dd.d2[0][0], d2);
            assert_eq!(g, d1);
            assert_eq!(h, d2);
        }
        Jet1dExpect::RelClose { d1, d2, tol } => {
            let (g, h) = tv_gh.unwrap();
            assert_rel_close(d.d[0], d1, tol);
            assert_rel_close(dd.d1[0], d1, tol);
            assert_rel_close(dd.d2[0][0], d2, tol);
            assert_rel_close(g, d1, tol);
            assert_rel_close(h, d2, tol);
        }
        Jet1dExpect::RelCloseZeroD2 { d1, tol } => {
            let (g, h) = tv_gh.unwrap();
            assert_rel_close(d.d[0], d1, tol);
            assert_rel_close(dd.d1[0], d1, tol);
            assert_eq!(dd.d2[0][0], 0.0);
            assert_rel_close(g, d1, tol);
            assert_eq!(h, 0.0);
        }
        Jet1dExpect::SelfConsistent { tol } => {
            let (g, h) = tv_gh.unwrap();
            assert_rel_close(d.d[0], dd.d1[0], tol);
            assert_rel_close(g, dd.d1[0], tol);
            assert_rel_close(h, dd.d2[0][0], tol);
        }
    }
    (scalar, dd)
}

#[allow(unused_macros)]
macro_rules! check_jet2_and_tape_parity_1d {
    ($x0:expr, $expect:expr, |$x:ident| $body:expr) => {
        crate::common::assert_jet2_and_tape_parity_1d(
            $x0,
            $expect,
            (
                |$x: f64| $body,
                |$x: ql_ad::Dual<1>| $body,
                |$x: ql_ad::Dual2<1>| $body,
                |$x: ql_ad::TapeVar<f64>| $body,
            ),
        )
    };
}
#[allow(unused_imports)]
pub(crate) use check_jet2_and_tape_parity_1d;
