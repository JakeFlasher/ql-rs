use super::{SabrCubeError, SabrCubeFit, SabrCubeGuess, SabrFitQuality, annual};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real};
use ql_math::levenberg_marquardt;
use ql_vol::OptionletModel;

pub(super) fn validate(c: &SabrCubeFit) -> Result<(), SabrCubeError> {
    if !(0.0..=1.).contains(&c.beta)
        || c.guesses.is_empty()
        || c.max_iterations == 0
        || ![
            c.optimizer_tolerance,
            c.max_quote_error,
            c.cutoff_shifted_strike,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
        || c.guesses.iter().any(|p| {
            !(p.alpha.is_finite()
                && p.alpha > 0.
                && p.nu.is_finite()
                && p.nu > 0.
                && p.rho.abs() < 1.)
        })
    {
        return Err(SabrCubeError::InvalidInput);
    }
    Ok(())
}
pub(super) fn section(
    c: &SabrCubeFit,
    model: OptionletModel,
    fwd: f64,
    t: f64,
    offsets: &[f64],
    vols: &[f64],
    target_atm: Option<f64>,
) -> Result<(SabrCubeGuess, SabrFitQuality), SabrCubeError> {
    let (normal, shift) = match model {
        OptionletModel::Normal => (true, 0.),
        OptionletModel::ShiftedLognormal { shift } => (false, shift),
    };
    let f = fwd + shift;
    if !f.is_finite() || f <= 0. {
        return Err(SabrCubeError::InvalidInput);
    }
    let marks = offsets
        .iter()
        .zip(vols)
        .filter_map(|(&offset, &v)| {
            let k = f + offset;
            (k >= c.cutoff_shifted_strike).then_some((offset, k, v))
        })
        .collect::<Vec<_>>();
    if marks.len() < 3 || marks.windows(2).any(|v| v[0].0 >= v[1].0) {
        return Err(SabrCubeError::Unidentified);
    }
    if marks
        .iter()
        .any(|&(_, k, v)| !k.is_finite() || !v.is_finite() || v <= 0.)
    {
        return Err(SabrCubeError::InvalidInput);
    }
    if ((normal && c.beta == 0.) || (!normal && c.beta == 1.))
        && marks.iter().all(|v| v.2 == marks[0].2)
    {
        return Err(SabrCubeError::Unidentified);
    }
    let residual = |x: &DVector<f64>| {
        let a = Dual::<3>::variable(x[0], 0).exp();
        let n = Dual::<3>::variable(x[1], 1).exp();
        let r = Dual::<3>::variable(x[2], 2).tanh();
        let mut err = DVector::zeros(marks.len());
        let mut jac = DMatrix::zeros(marks.len(), 3);
        for (i, &(offset, k, v)) in marks.iter().enumerate() {
            let z = annual(
                normal,
                Dual::from_value(f),
                Dual::from_value(k),
                Dual::from_value(-offset),
                t,
                a,
                c.beta,
                n,
                r,
            );
            err[i] = z.val - v;
            for j in 0..3 {
                jac[(i, j)] = z.d[j];
            }
        }
        (err, jac)
    };
    let mut best: Option<(SabrCubeGuess, SabrFitQuality)> = None;
    let mut singular = false;
    for seed in &c.guesses {
        let x0 = DVector::from_vec(vec![seed.alpha.ln(), seed.nu.ln(), seed.rho.atanh()]);
        let Ok(mut x) = levenberg_marquardt(x0, residual, c.optimizer_tolerance, c.max_iterations)
        else {
            continue;
        };
        if let Some(target) = target_atm {
            // Fixing alpha after the fit must not rescue an unidentified or
            // unacceptable unconstrained wing fit.
            let (e, j) = residual(&x);
            if e.amax() > c.max_quote_error {
                continue;
            }
            if !full_rank(j) {
                singular = true;
                continue;
            }
            let n = x[1].exp();
            let r = x[2].tanh();
            let err = |log_alpha: f64| {
                annual(normal, f, f, 0., t, log_alpha.exp(), c.beta, n, r) - target
            };
            let Some(y) = atm_root(err, x[0], c) else {
                continue;
            };
            x[0] = y;
        }
        let p = SabrCubeGuess {
            alpha: x[0].exp(),
            nu: x[1].exp(),
            rho: x[2].tanh(),
        };
        if !(p.alpha > 0. && p.nu > 0. && p.rho.abs() < 1.) {
            continue;
        }
        let (err, j) = residual(&x);
        let q = SabrFitQuality {
            max_error: err.amax(),
            rms_error: err.norm() / ((marks.len() - 1) as f64).sqrt(),
            quotes_used: marks.len(),
        };
        if q.max_error > c.max_quote_error
            || !q.rms_error.is_finite()
            || err.iter().zip(&marks).any(|(e, (_, _, v))| e + v <= 0.)
        {
            continue;
        }
        if !full_rank(j) {
            singular = true;
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(_, old)| q.rms_error < old.rms_error)
        {
            best = Some((p, q));
        }
    }
    best.ok_or(if singular {
        SabrCubeError::Unidentified
    } else {
        SabrCubeError::Calibration
    })
}

fn full_rank(j: DMatrix<f64>) -> bool {
    if !j.iter().all(|x| x.is_finite()) {
        return false;
    }
    let sv = j.svd(false, false).singular_values;
    sv.min() > f64::EPSILON.sqrt() * sv.max()
}

// The single-pass convention fixes nu and rho. Bracket a positive ATM alpha
// locally around the original fit, in log coordinates.
fn atm_root(err: impl Fn(f64) -> f64, guess: f64, c: &SabrCubeFit) -> Option<f64> {
    let center = err(guess);
    if center == 0. {
        return Some(guess);
    }
    let mut step = 0.1;
    let (min, max) = (f64::from_bits(1).ln(), f64::MAX.ln());
    for _ in 0..c.max_iterations {
        let edges = [(guess - step).max(min), (guess + step).min(max)];
        for edge in edges {
            let y = err(edge);
            if y == 0. {
                return Some(edge);
            }
            if y.is_finite() && y.signum() != center.signum() {
                return ql_math::brent_solve(
                    &err,
                    guess.min(edge),
                    guess.max(edge),
                    c.optimizer_tolerance,
                    c.max_iterations,
                )
                .ok();
            }
        }
        if edges == [min, max] {
            break;
        }
        step *= 2.;
    }
    None
}
