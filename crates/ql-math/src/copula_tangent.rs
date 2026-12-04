//! Transport scaled local derivatives when marginal directions nearly coincide.
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as W};

fn lift<T: Real>(args: [T; 3], value: f64, g: [W; 3], h: [W; 6]) -> T {
    let [uu, uv, ut, vv, vt, tt] = h;
    T::lift_jet2(
        &args,
        value,
        &Jet2Term {
            grad: g,
            hess: [[uu, uv, ut], [uv, vv, vt], [ut, vt, tt]],
        },
    )
}

// If ordinary marginal partials nearly cancel on (du,dv)=(1,σ), use
// the analytic tangent derivative. For curvature use
//   Ftt·du² + 2 Fuv·du·(dv−σdu) + Fvv·(dv−σdu)(dv+σdu),
// retaining both a tiny cross-partial and a tiny tangent curvature.
pub(crate) fn tangent_lift<T: Real>(
    [u, v, t]: [T; 3],
    value: f64,
    g: [W; 3],
    h: [W; 6],
    sig: f64,
    [gt, htt, hut, hvt, htp]: [W; 5],
) -> T {
    let exp = |x: W| {
        if x.is_zero() { i64::MIN / 2 } else { x.exp2 }
    };
    let grade = exp(gt) + 4 < exp(g[0]).max(exp(g[1]));
    let curve = exp(htt) + 4 < exp(h[0]).max(exp(h[1])).max(exp(h[3]));
    let cross = exp(htp) + 4 < exp(h[2]).max(exp(h[4]));
    let mix_v = exp(hvt) + 4 < exp(h[1]).max(exp(h[3]));
    let mix_u = exp(hut) + 4 < exp(h[0]).max(exp(h[1]));
    if !(grade || curve || cross || mix_v || mix_u) {
        return lift([u, v, t], value, g, h);
    }
    let axis = |s: f64| {
        let a = if s > 0. { v + u } else { v - u };
        if a.all_lanes_finite() {
            (a, 1.)
        } else {
            (v * 0.5 + u * (0.5 * s), 2.)
        }
    };
    let (n, nscale) = axis(-sig);
    let (sum, sscale) = if curve { axis(sig) } else { (T::zero(), 1.) };
    let zero = W::ZERO;
    let mut grad = [g[0], g[1], g[2], zero, zero];
    let mut mat = [[zero; 5]; 5];
    mat[0][0] = h[0];
    mat[0][1] = h[1];
    mat[0][2] = h[2];
    mat[1][1] = h[3];
    mat[1][2] = h[4];
    mat[2][2] = h[5];
    if grade {
        grad[0] = gt;
        grad[1] = zero;
        grad[3] = g[1] * nscale;
    }
    if cross {
        mat[0][2] = htp;
        mat[1][2] = zero;
        mat[2][3] = h[4] * nscale;
    }
    let mut correction = None;
    if mix_v && (!mix_u || exp(hvt) <= exp(hut)) {
        mat[1][1] = zero;
        mat[3][3] = h[3] * (nscale * nscale);
        if curve {
            mat[0][0] = htt;
            mat[0][1] = zero;
            mat[0][3] = hvt * nscale;
        } else {
            mat[0][1] = hvt;
            correction = Some((0, -h[3]));
        }
    } else if mix_u {
        mat[0][0] = zero;
        mat[3][3] = h[0] * (nscale * nscale);
        if curve {
            mat[1][1] = htt;
            mat[0][1] = zero;
            mat[1][3] = hut * (-nscale);
        } else {
            mat[0][1] = hut * sig;
            correction = Some((1, -h[0]));
        }
    } else if curve {
        mat[0][1] = zero;
        if exp(h[0]) >= exp(h[3]) {
            mat[0][0] = htt;
            mat[1][1] = zero;
            mat[0][3] = h[1] * nscale;
            mat[3][4] = h[3] * (0.5 * nscale * sscale);
        } else {
            mat[1][1] = htt;
            mat[0][0] = zero;
            mat[1][3] = h[1] * (-sig * nscale);
            mat[3][4] = h[0] * (-0.5 * nscale * sscale);
        }
    }
    if let Some((i, c)) = correction {
        let mut term = Jet2Term::zero();
        term.grad = grad;
        for (i, row) in term.hess.iter_mut().enumerate() {
            for (j, q) in row.iter_mut().enumerate() {
                *q = mat[i.min(j)][i.max(j)];
            }
        }
        let mut extra = Jet2Term::zero();
        extra.hess[i][i] = c;
        return T::lift_jet2_terms(&[u, v, t, n, sum], value, &[term, extra]);
    }

    T::lift_jet2_fn(
        &[u, v, t, n, sum],
        value,
        |i| grad[i],
        |i, j| mat[i.min(j)][i.max(j)],
    )
}
