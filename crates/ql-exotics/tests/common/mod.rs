use ql_ad::{Dual, Dual2};

pub fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

/// Checks full 1st-order (`Dual<N>`) gradient and 2nd-order (`Dual2<N>`) Hessian diagonal
/// and mixed partials against central finite differences.
#[allow(clippy::too_many_arguments)]
pub fn check_dual_and_dual2_vs_fd<const N: usize>(
    x0: [f64; N],
    steps: [f64; N],
    eval_f64: impl Fn([f64; N]) -> f64,
    eval_dual: impl Fn([Dual<N>; N]) -> Dual<N>,
    eval_dual2: impl Fn([Dual2<N>; N]) -> Dual2<N>,
    grad_rtol: f64,
    hess_rtol: f64,
    ctx: &str,
) {
    let p0 = eval_f64(x0);
    let d1_in: [Dual<N>; N] = core::array::from_fn(|i| Dual::variable(x0[i], i));
    let d1_out = eval_dual(d1_in);
    assert_close(
        d1_out.val,
        p0,
        1e-12 * p0.abs().max(1.0),
        &format!("{ctx} Dual primal"),
    );

    let d2_in: [Dual2<N>; N] = core::array::from_fn(|i| Dual2::variable(x0[i], i));
    let d2_out = eval_dual2(d2_in);
    assert_close(
        d2_out.val,
        p0,
        1e-12 * p0.abs().max(1.0),
        &format!("{ctx} Dual2 primal"),
    );

    for i in 0..N {
        let h = steps[i];
        let mut xp = x0;
        let mut xm = x0;
        xp[i] += h;
        xm[i] -= h;
        let fp = eval_f64(xp);
        let fm = eval_f64(xm);
        let fd1 = (fp - fm) / (2.0 * h);
        let fd2 = (fp - 2.0 * p0 + fm) / (h * h);

        assert_close(
            d1_out.d[i],
            d2_out.d1[i],
            1e-11 * d1_out.d[i].abs().max(1.0),
            &format!("{ctx} Dual vs Dual2 grad[{i}]"),
        );
        assert_close(
            d1_out.d[i],
            fd1,
            grad_rtol * fd1.abs().max(1.0),
            &format!("{ctx} grad[{i}] vs FD"),
        );
        assert_close(
            d2_out.d2[i][i],
            fd2,
            hess_rtol * fd2.abs().max(1.0),
            &format!("{ctx} hess[{i},{i}] vs FD"),
        );

        for j in (i + 1)..N {
            let hj = steps[j];
            let mut xpp = x0;
            let mut xpm = x0;
            let mut xmp = x0;
            let mut xmm = x0;
            xpp[i] += h;
            xpp[j] += hj;
            xpm[i] += h;
            xpm[j] -= hj;
            xmp[i] -= h;
            xmp[j] += hj;
            xmm[i] -= h;
            xmm[j] -= hj;
            let fd_ij =
                (eval_f64(xpp) - eval_f64(xpm) - eval_f64(xmp) + eval_f64(xmm)) / (4.0 * h * hj);
            assert_close(
                d2_out.d2[i][j],
                fd_ij,
                hess_rtol * fd_ij.abs().max(1.0),
                &format!("{ctx} hess[{i},{j}] vs FD"),
            );
        }
    }
}

macro_rules! check_ad_vs_fd {
    ($x0:expr, $steps:expr, |$p:ident| $body:expr, $grad_rtol:expr, $hess_rtol:expr, $ctx:expr $(,)?) => {
        crate::common::check_dual_and_dual2_vs_fd(
            $x0,
            $steps,
            |$p| $body,
            |$p| $body,
            |$p| $body,
            $grad_rtol,
            $hess_rtol,
            $ctx,
        )
    };
}
