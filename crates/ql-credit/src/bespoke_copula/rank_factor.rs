//! A narrow conditional normal transition must not fall between fixed Gaussian
//! factor nodes. Both snapshots share a subdivision in the same latent factor.
use super::{
    BespokeCopulaError, ConditionalScenario, FactorCopulaFamily, inv_norm_cdf, resolve_loadings,
};
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;
pub(super) type Scenarios<T> = Vec<ConditionalScenario<T>>;
pub(super) fn sharp<T: Real>(family: &FactorCopulaFamily<T>) -> bool {
    matches!(family,FactorCopulaFamily::Gaussian{loadings} if loadings.iter().any(|b|b.val().abs()>0.975))
}
pub(super) fn paired<T: Real>(
    before: &[T],
    after: &[T],
    family: &FactorCopulaFamily<T>,
) -> Result<(Scenarios<T>, Scenarios<T>), BespokeCopulaError> {
    let FactorCopulaFamily::Gaussian { loadings } = family else {
        unreachable!()
    };
    let betas = resolve_loadings(loadings, after.len())?;
    let inv: Vec<_> = betas
        .iter()
        .map(|&b| T::one() / ((T::one() - b) * (T::one() + b)).sqrt())
        .collect();
    let thresholds = |qs: &[T]| {
        qs.iter()
            .map(|&q| (q.val() > 0.).then(|| inv_norm_cdf(q)))
            .collect::<Vec<_>>()
    };
    let p = thresholds(before);
    let q = thresholds(after);
    let mut cuts = vec![
        -39., -28., -20., -14., -9., -6., -3., 0., 3., 6., 9., 14., 20., 28., 39.,
    ];
    for group in [&p, &q] {
        for (i, th) in group.iter().enumerate() {
            if let Some(th) = th
                && betas[i].val() != 0.
            {
                for z in [-12., -6., -3., 0., 3., 6., 12.] {
                    let x = (th.val() - z / inv[i].val()) / betas[i].val();
                    if x.abs() < 39. {
                        cuts.push(x);
                    }
                }
            }
        }
    }
    cuts.sort_by(f64::total_cmp);
    cuts.dedup();
    let rule = gauss_legendre(16);
    let snap = |thresholds: &[Option<T>], z: f64, w: f64| ConditionalScenario {
        weight: T::from_f64(w),
        cond_probs: thresholds
            .iter()
            .enumerate()
            .map(|(i, th)| th.map_or(T::zero(), |v| ((v - betas[i] * z) * inv[i]).norm_cdf()))
            .collect(),
    };
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for c in cuts.windows(2) {
        let half = (c[1] - c[0]) * 0.5;
        let mid = c[0] + half;
        for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
            let z = u.mul_add(half, mid);
            let w = w * half * z.norm_pdf();
            if !before.is_empty() {
                a.push(snap(&p, z, w));
            }
            b.push(snap(&q, z, w));
        }
    }
    Ok((a, b))
}
