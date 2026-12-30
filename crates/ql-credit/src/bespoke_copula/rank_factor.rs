//! Keep narrow conditional transitions between factor nodes resolved. Paired
//! snapshots use the same latent factors on both sides of a payment interval.
use super::{
    BespokeCopulaError, ConditionalScenario, FactorCopulaFamily, NORMAL_TRAP_44,
    gamma_unit_mean_quad_f64, gaussian_factor_quad_nodes, inv_norm_cdf, inv_student_t_cdf_exact,
    resolve_loadings,
};
use ql_ad::Real;
use ql_math::quadrature::gauss_legendre;

pub(super) type Scenarios<T> = Vec<ConditionalScenario<T>>;

pub(super) const SHARP_LOADING: f64 = 0.975;
pub(super) fn sharp<T: Real>(family: &FactorCopulaFamily<T>) -> bool {
    match family {
        FactorCopulaFamily::Gaussian { loadings }
        | FactorCopulaFamily::StudentT { loadings, .. } => {
            loadings.iter().any(|b| b.val().abs() > SHARP_LOADING)
        }
        FactorCopulaFamily::Clayton { theta } => theta.val() > 8.0,
        _ => false,
    }
}

pub(super) fn thresholds<T: Real>(
    qs: &[T],
    df: Option<f64>,
) -> Result<Vec<Option<T>>, BespokeCopulaError> {
    qs.iter()
        .map(|&q| {
            if q.val() == 0.0 {
                Ok(None)
            } else if let Some(nu) = df {
                inv_student_t_cdf_exact(q, nu).map(Some)
            } else {
                Ok(Some(inv_norm_cdf(q)))
            }
        })
        .collect()
}

// Conditional on V/nu the Student-t model is Gaussian with thresholds
// multiplied by sqrt(V/nu). Use the same rule for prices and rho tangents.
pub(super) fn normal_nodes<T: Real>(
    before: &[Option<T>],
    after: &[Option<T>],
    betas: &[T],
    inv: &[T],
    df: Option<f64>,
    split: bool,
    mut visit: impl FnMut(f64, f64, f64),
) {
    let max_beta = betas.iter().map(|b| b.val().abs()).fold(0., f64::max);
    let mut at_scale = |s: f64, ws: f64| {
        if split {
            let transitions = [before, after].into_iter().flat_map(|group| {
                group
                    .iter()
                    .enumerate()
                    .filter_map(|(i, th)| th.map(|x| (x.val() * s, betas[i].val(), inv[i].val())))
            });
            split_normal_nodes(transitions, |z, w| visit(s, z, ws * w));
        } else {
            let (nodes, weights) = if df.is_some() && max_beta <= 0.78 {
                let (x, w) = &*NORMAL_TRAP_44;
                (&x[..], &w[..])
            } else {
                gaussian_factor_quad_nodes(max_beta)
            };
            for (&z, &w) in nodes.iter().zip(weights) {
                if df.is_none() || ws * w >= 1e-20 {
                    visit(s, z, ws * w);
                }
            }
        }
    };
    // A common positive scale cannot change a sign test. Only collapse
    // such rows when both snapshots are available on a shared split.
    let scale_free = split
        && before
            .iter()
            .chain(after)
            .flatten()
            .all(|v| v.val() == 0. && !v.has_nonzero_derivative_lanes());
    if let Some(nu) = df
        && !scale_free
    {
        let (scales, weights) = gamma_unit_mean_quad_f64(nu);
        for (s, w) in scales.into_iter().zip(weights) {
            at_scale(s.sqrt(), w);
        }
    } else {
        at_scale(1., 1.);
    }
}

pub(super) fn paired<T: Real>(
    before: &[T],
    after: &[T],
    family: &FactorCopulaFamily<T>,
    split: bool,
) -> Result<(Scenarios<T>, Scenarios<T>), BespokeCopulaError> {
    if let FactorCopulaFamily::Clayton { theta } = family {
        return clayton(before, after, *theta);
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    visit_normal(before, after, family, split, |left, right| {
        if let Some(sc) = left {
            a.push(sc);
        }
        b.push(right);
    })?;
    Ok((a, b))
}

pub(super) fn visit_normal<T: Real>(
    before: &[T],
    after: &[T],
    family: &FactorCopulaFamily<T>,
    split: bool,
    mut visit: impl FnMut(Option<ConditionalScenario<T>>, ConditionalScenario<T>),
) -> Result<(), BespokeCopulaError> {
    let (loadings, df) = match family {
        FactorCopulaFamily::Gaussian { loadings } => (loadings, None),
        FactorCopulaFamily::StudentT {
            loadings,
            df_market,
        } => {
            if !df_market.is_finite() || *df_market <= 2.0 {
                return Err(BespokeCopulaError::InvalidInput(
                    "StudentT copula requires df_market > 2.0",
                ));
            }
            (loadings, Some(*df_market))
        }
        _ => unreachable!("expected an elliptical factor"),
    };
    let betas = resolve_loadings(loadings, after.len())?;
    if after.len() == 1 {
        let exact = |qs: &[T]| ConditionalScenario {
            weight: T::one(),
            cond_probs: qs.to_vec(),
        };
        visit((!before.is_empty()).then(|| exact(before)), exact(after));
        return Ok(());
    }
    let inv: Vec<_> = betas
        .iter()
        .map(|&b| T::one() / ((T::one() - b) * (T::one() + b)).sqrt())
        .collect();
    let p = thresholds(before, df)?;
    let q = thresholds(after, df)?;
    let snap = |thresholds: &[Option<T>], s: f64, z: f64, w: f64| ConditionalScenario {
        weight: T::from_f64(w),
        cond_probs: thresholds
            .iter()
            .enumerate()
            .map(|(i, th)| th.map_or(T::zero(), |v| ((v * s - betas[i] * z) * inv[i]).norm_cdf()))
            .collect(),
    };
    normal_nodes(&p, &q, &betas, &inv, df, split, |s, z, w| {
        visit(
            (!before.is_empty()).then(|| snap(&p, s, z, w)),
            snap(&q, s, z, w),
        );
    });
    Ok(())
}

// For Y ~ Gamma(1/theta,1), x = log(Y)/theta has density proportional
// to exp(x-exp(theta*x)). The conditional probability exp(-Y*(q^-theta-1))
// changes over width 1/theta. Split there without ever forming q^-theta.
fn clayton<T: Real>(
    before: &[T],
    after: &[T],
    theta: T,
) -> Result<(Scenarios<T>, Scenarios<T>), BespokeCopulaError> {
    if !theta.all_lanes_finite() || theta.val() <= 0. {
        return Err(BespokeCopulaError::InvalidInput(
            "invalid Clayton parameter",
        ));
    }
    let centers = |qs: &[T]| {
        qs.iter()
            .map(|&q| {
                (q.val() > 0.).then(|| {
                    let l = q.ln();
                    l - (-(theta * l).exp_m1()).ln() / theta
                })
            })
            .collect::<Vec<_>>()
    };
    let p = centers(before);
    let q = centers(after);
    let right = 7. / theta.val();
    let mut cuts = vec![right];
    for c in p.iter().chain(&q).flatten().map(|v| v.val()).chain([0.]) {
        for z in [-36., -18., -9., -4., -2., 0., 2., 4., 5., 6., 7.] {
            let x = c + z / theta.val();
            if x < right {
                cuts.push(x);
            }
        }
    }
    let left = cuts.iter().copied().fold(0., f64::min) - 42.;
    let mut x = 0.;
    while x > left {
        cuts.push(x);
        x -= 8.;
    }
    cuts.push(left);
    let mut total = T::zero();
    let (mut a, mut b) = (Vec::new(), Vec::new());
    integrate_panels(cuts, |x: f64, w| {
        let weight = (T::from_f64(x) - (theta * x).exp()).exp() * w;
        total += weight;
        let snap = |cs: &[Option<T>]| ConditionalScenario {
            weight,
            cond_probs: cs
                .iter()
                .map(|c| {
                    c.map_or(T::zero(), |c| {
                        let z = (T::from_f64(x) - c) * theta;
                        if z.val() > 7. {
                            T::zero()
                        } else {
                            (-z.exp()).exp()
                        }
                    })
                })
                .collect(),
        };
        if !p.is_empty() {
            a.push(snap(&p));
        }
        b.push(snap(&q));
    });
    for sc in a.iter_mut().chain(&mut b) {
        sc.weight /= total;
        if !sc.weight.all_lanes_finite() || sc.cond_probs.iter().any(|v| !v.all_lanes_finite()) {
            return Err(BespokeCopulaError::SolverFailed(
                "nonfinite Clayton factor".into(),
            ));
        }
    }
    Ok((a, b))
}

// Each conditional CDF has a narrow transition at its own threshold.
// Both endpoints use the same nodes when integrating a default interval.
pub(crate) fn split_normal_nodes<T: Real>(
    transitions: impl IntoIterator<Item = (T, f64, f64)>,
    mut visit: impl FnMut(T, T),
) {
    let mut cuts = Vec::new();
    for (threshold, beta, inv) in transitions {
        if beta != 0. {
            for z in [-12., -6., -3., 0., 3., 6., 12.] {
                let x = (threshold - z / inv) / beta;
                if x.val().abs() < 39. {
                    cuts.push(x)
                }
            }
        }
    }
    cuts.extend(
        [
            -39., -28., -20., -14., -9., -6., -3., 0., 3., 6., 9., 14., 20., 28., 39.,
        ]
        .map(T::from_f64),
    );
    integrate_panels(cuts, |z, w| visit(z, w * z.norm_pdf()));
}
fn integrate_panels<T: Real>(mut cuts: Vec<T>, mut visit: impl FnMut(T, T)) {
    cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
    cuts.dedup_by(|x, y| x.val() == y.val());
    let rule = gauss_legendre(16);
    for c in cuts.windows(2) {
        let half = (c[1] - c[0]) * 0.5;
        let mid = c[0] + half;
        for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
            let z = T::from_f64(u).mul_add(half, mid);
            visit(z, half * w);
        }
    }
}
