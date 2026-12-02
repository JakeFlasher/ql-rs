#![allow(dead_code)]

use ql_ad::Dual2;

pub fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let err = (actual - expected).abs();
    assert!(
        err <= tol,
        "{ctx}: actual = {actual:.16e}, expected = {expected:.16e}, err = {err:.3e} > tol = {tol:.3e}"
    );
}

pub fn fd2_first<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

pub fn fd2_second_diag<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
}

// 6th-order 7-point central finite-difference helpers so oracle truncation + roundoff < 5e-11.
pub fn fd4_first<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    ((f(x + 3.0 * h) - f(x - 3.0 * h)) - 9.0 * (f(x + 2.0 * h) - f(x - 2.0 * h))
        + 45.0 * (f(x + h) - f(x - h)))
        / (60.0 * h)
}

pub fn fd4_second_diag<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (-9.0 * (f(x + 4.0 * h) + f(x - 4.0 * h)) + 128.0 * (f(x + 3.0 * h) + f(x - 3.0 * h))
        - 1008.0 * (f(x + 2.0 * h) + f(x - 2.0 * h))
        + 8064.0 * (f(x + h) + f(x - h))
        - 14350.0 * f(x))
        / (5040.0 * h * h)
}

pub fn fd4_second_mixed<F: Fn(f64, f64) -> f64>(f: F, x: f64, y: f64, hx: f64, hy: f64) -> f64 {
    let dy = |xv: f64| {
        (-f(xv, y + 2.0 * hy) + 8.0 * f(xv, y + hy) - 8.0 * f(xv, y - hy) + f(xv, y - 2.0 * hy))
            / (12.0 * hy)
    };
    (-dy(x + 2.0 * hx) + 8.0 * dy(x + hx) - 8.0 * dy(x - hx) + dy(x - 2.0 * hx)) / (12.0 * hx)
}

pub fn assert_dual2_matches_fd4<const N: usize>(
    jet: Dual2<N>,
    p0: [f64; N],
    steps: &[(f64, f64, f64)],
    tol: f64,
    label: &str,
    eval_primal: impl Fn([f64; N]) -> f64,
) {
    for (i, &(h1, h2, hm_i)) in steps.iter().enumerate() {
        let d1_fd = fd4_first(
            |x| {
                let mut q = p0;
                q[i] = x;
                eval_primal(q)
            },
            p0[i],
            h1,
        );
        let d2_fd = fd4_second_diag(
            |x| {
                let mut q = p0;
                q[i] = x;
                eval_primal(q)
            },
            p0[i],
            h2,
        );
        assert_close(jet.d1[i], d1_fd, tol, &format!("{label} d1[{i}]"));
        assert_close(jet.d2[i][i], d2_fd, tol, &format!("{label} d2[{i}][{i}]"));
        if hm_i > 0.0 {
            for (j, &(_, _, hm_j)) in steps.iter().enumerate().skip(i + 1) {
                if hm_j > 0.0 {
                    let d2_mix = fd4_second_mixed(
                        |xi, xj| {
                            let mut q = p0;
                            q[i] = xi;
                            q[j] = xj;
                            eval_primal(q)
                        },
                        p0[i],
                        p0[j],
                        hm_i,
                        hm_j,
                    );
                    assert_close(jet.d2[i][j], d2_mix, tol, &format!("{label} d2[{i}][{j}]"));
                }
            }
        }
    }
}
