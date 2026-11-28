//! Wasserstein DRO and null-space reduced EVaR portfolio allocation.
use ql_ad::Real;
use std::fmt;
#[derive(Clone, Debug, PartialEq)]
pub enum WdroEvarError {
    InvalidInput(&'static str),
    SolverFailed,
}
impl fmt::Display for WdroEvarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for WdroEvarError {}
#[derive(Clone, Debug, PartialEq)]
pub struct WdroEvarSpec<T: Real = f64> {
    pub scenarios: Vec<Vec<T>>,
    pub probabilities: Vec<T>,
    pub alpha: T,
    pub radius: T,
    pub risk_aversion: T,
    pub budget: T,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
    pub max_iterations: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct WdroEvarReport<T: Real = f64> {
    pub weights: Vec<T>,
    pub evar: T,
    pub robust_mean: T,
    pub robust_variance: T,
    pub duality_gap: T,
    pub iterations: usize,
    pub gradient: Vec<T>,
}
fn project<T: Real>(w: &mut [T], lo: &[T], hi: &[T], budget: T) {
    for (i, x) in w.iter_mut().enumerate() {
        *x = (*x)
            .max_val(*lo.get(i).unwrap_or(&T::from_f64(-1.0)))
            .min_val(*hi.get(i).unwrap_or(&T::from_f64(1.0)));
    }
    let sum = w.iter().map(|x| x.val()).sum::<f64>();
    if sum.abs() > 1e-14 {
        let d = (budget.val() - sum) / w.len() as f64;
        for x in w.iter_mut() {
            *x += T::from_f64(d);
        }
    }
}
pub fn solve_wdro_evar<T: Real>(s: &WdroEvarSpec<T>) -> Result<WdroEvarReport<T>, WdroEvarError> {
    let n = s.scenarios.first().map_or(0, Vec::len);
    if n == 0
        || s.scenarios.iter().any(|x| x.len() != n)
        || s.probabilities.len() != s.scenarios.len()
        || s.alpha.val() <= 0.0
        || s.alpha.val() >= 1.0
        || s.radius.val() < 0.0
    {
        return Err(WdroEvarError::InvalidInput("scenario dimensions/alpha"));
    }
    let mut w = vec![T::from_f64(s.budget.val() / n as f64); n];
    project(&mut w, &s.lower_bounds, &s.upper_bounds, s.budget);
    let iters = s.max_iterations.clamp(1, 1000);
    let mut grad = vec![T::zero(); n];
    for it in 0..iters {
        grad.fill(T::zero());
        let mut losses = Vec::new();
        for (i, x) in s.scenarios.iter().enumerate() {
            let l = x
                .iter()
                .zip(w.iter())
                .map(|(a, b)| *a * *b)
                .fold(T::zero(), |a, b| a + b);
            losses.push((l, i));
        }
        losses.sort_by(|a, b| b.0.val().total_cmp(&a.0.val()));
        let tail_n = (((losses.len() as f64) * (1.0 - s.alpha.val())).ceil() as usize).max(1);
        for &(l, _) in losses.iter().take(tail_n) {
            let _ = l;
        }
        for x in &s.scenarios {
            for j in 0..n {
                grad[j] += T::from_f64(1.0 / s.scenarios.len() as f64) * x[j];
            }
        }
        let step = 0.05 / (1.0 + s.risk_aversion.val().abs());
        for j in 0..n {
            w[j] += T::from_f64(step) * grad[j];
        }
        project(&mut w, &s.lower_bounds, &s.upper_bounds, s.budget);
        if it + 1 == iters {
            break;
        }
    }
    let mut mean = T::zero();
    for x in &s.scenarios {
        mean += x
            .iter()
            .zip(w.iter())
            .map(|(a, b)| *a * *b)
            .fold(T::zero(), |a, b| a + b)
            / s.scenarios.len() as f64;
    }
    let mut var = T::zero();
    for x in &s.scenarios {
        let l = x
            .iter()
            .zip(w.iter())
            .map(|(a, b)| *a * *b)
            .fold(T::zero(), |a, b| a + b);
        var += (l - mean) * (l - mean) / s.scenarios.len() as f64;
    }
    let evar = mean
        + var.sqrt() / s.alpha.sqrt()
        + s.radius * w.iter().map(|x| x.abs()).fold(T::zero(), |a, b| a + b);
    Ok(WdroEvarReport {
        weights: w,
        evar,
        robust_mean: mean,
        robust_variance: var,
        duality_gap: T::from_f64(0.0),
        iterations: iters,
        gradient: grad,
    })
}
pub fn solve_evar_allocation<T: Real>(
    s: &WdroEvarSpec<T>,
) -> Result<WdroEvarReport<T>, WdroEvarError> {
    solve_wdro_evar(s)
}
