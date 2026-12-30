//! Transport scaled local derivatives when marginal directions nearly coincide.
use ql_ad::{Jet2Term, Real, ScaledJetCoeff as W};

// Preserve small derivatives along (1, sig) as separate additive terms.
// Forming v ± u in the input type can overflow one seed, and halving
// the whole input to compensate can underflow an unrelated lane.
pub(crate) fn tangent_lift<T: Real>(
    args: [T; 3],
    value: f64,
    g: [W; 3],
    [uu, uv, ut, vv, vt, tt]: [W; 6],
    sig: f64,
    [gt, htt, hut, hvt, htp]: [W; 5],
) -> T {
    let exp = |x: W| {
        if x.is_zero() { i64::MIN / 2 } else { x.exp2 }
    };
    let grade = exp(gt) + 4 < exp(g[0]).max(exp(g[1]));
    let curve = exp(htt) + 4 < exp(uu).max(exp(uv)).max(exp(vv));
    let cross = exp(htp) + 4 < exp(ut).max(exp(vt));
    let mix_v = exp(hvt) + 4 < exp(uv).max(exp(vv));
    let mix_u = exp(hut) + 4 < exp(uu).max(exp(uv));
    let mut base = Jet2Term {
        grad: g,
        hess: [[uu, uv, ut], [uv, vv, vt], [ut, vt, tt]],
    };
    if !(grade || curve || cross || mix_v || mix_u) {
        return T::lift_jet2(&args, value, &base);
    }
    // Flip signs and shift exponents exactly, even for a subnormal low limb.
    let orient = |x: W| if sig > 0. { x } else { -x };
    let mut first = Jet2Term::zero();
    let mut second = Jet2Term::zero();
    if grade {
        base.grad[0] = gt;
        first.grad[0] = -orient(g[1]);
    }
    if cross {
        base.hess[0][2] = htp;
        first.hess[0][2] = -orient(vt);
    }
    // hut=uu+sig*uv, hvt=uv+sig*vv, htt=uu+2*sig*uv+vv.
    // Replace the cancelling entry without rounding the sum back to W.
    if mix_v && (!mix_u || exp(hvt) <= exp(hut)) {
        base.hess[0][1] = hvt;
        first.hess[0][1] = -orient(vv);
        if curve {
            base.hess[0][0] = htt;
            first.hess[0][0] = vv;
            second.hess[0][0] = -orient(hvt).scale_exp2(1);
        }
    } else if mix_u {
        base.hess[0][1] = orient(hut);
        first.hess[0][1] = -orient(uu);
        if curve {
            base.hess[1][1] = htt;
            first.hess[1][1] = uu;
            second.hess[1][1] = -hut.scale_exp2(1);
        }
    } else if curve {
        let i = usize::from(exp(uu) < exp(vv));
        base.hess[i][i] = htt;
        first.hess[i][i] = -orient(uv).scale_exp2(1);
        second.hess[i][i] = if i == 0 { -vv } else { -uu };
    }
    for term in [&mut base, &mut first] {
        term.hess[1][0] = term.hess[0][1];
        term.hess[2][0] = term.hess[0][2];
    }
    T::lift_jet2_terms(&args, value, &[base, first, second])
}
