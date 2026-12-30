//! Empirical conditional portfolio law with one coherent spot recovery per
//! sampled default. All paths share the history and retain original face units.
mod empirical;
pub use empirical::*;

mod rank;
pub use rank::*;

use super::{
    LossSum, TrancheError, TrancheHistory, TrancheLossLaw, TranchePoolName, checked_strikes,
    pool::PoolState,
};
use crate::GaussianSpotRecovery;
use ql_math::{PhiloxRng, normal_log_cdf};
use ql_time::Date;

type Result<T> = std::result::Result<T, TrancheError>;
#[derive(Clone, Copy, Debug)]
struct Mark {
    default_cut: f64,
    latent: f64,
    lgd: f64,
    recovered: f64,
}

// A monotone coordinate even when ordinary PD or survival rounds to zero.
fn hazard_cut(h: f64) -> Result<f64> {
    if !h.is_finite() || h < 0. {
        return Err(TrancheError::Numerical);
    }
    Ok(if h <= std::f64::consts::LN_2 {
        (-(-h).exp_m1()).ln()
    } else {
        h
    })
}

/// Equally weighted survivor scenarios conditional on as_of. The marginal
/// curves in the shared pool supply conditional default probabilities; the
/// supplied models and factors are *not* a Bayesian posterior of the history.
#[derive(Clone, Debug)]
pub struct DatedSpotLossPool<'a> {
    state: PoolState<'a, f64>,
    marks: Vec<Mark>, // in [path][survivor] order
    paths: usize,
    observed: Vec<ObservedSpotDefault>,
}

impl<'a> DatedSpotLossPool<'a> {
    fn panel(
        as_of: Date,
        names: &[TranchePoolName<'a>],
        models: &[GaussianSpotRecovery],
        paths: usize,
    ) -> Result<(Self, usize)> {
        let state = PoolState::new(as_of, names)?;
        let live = models.len();
        if paths == 0 || live != state.survivor_indices().len() {
            return Err(TrancheError::Shape);
        }
        let factors = models.first().map_or(0, GaussianSpotRecovery::factor_count);
        for (&j, m) in state.survivor_indices().iter().zip(models) {
            if m.factor_count() != factors {
                return Err(TrancheError::Shape);
            }
            if names[j].recovery != m.market_recovery() {
                return Err(TrancheError::InconsistentLoss);
            }
        }
        let count = live.checked_mul(paths).ok_or(TrancheError::Numerical)?;
        let cols = live
            .checked_mul(2)
            .and_then(|n| n.checked_add(factors))
            .ok_or(TrancheError::Numerical)?;
        let mut marks = Vec::new();
        marks
            .try_reserve_exact(count)
            .map_err(|_| TrancheError::Numerical)?;
        let mut observed = Vec::new();
        for (issuer, n) in names.iter().enumerate() {
            if let crate::TrancheNameStatus::Defaulted {
                event,
                order,
                settlement,
            } = n.status
            {
                observed.push(ObservedSpotDefault {
                    issuer,
                    event,
                    order,
                    settlement,
                    loss_given_default: 1. - n.recovery,
                });
            }
        }
        observed.sort_by_key(|e| (e.event, e.order));
        Ok((
            Self {
                state,
                marks,
                paths,
                observed,
            },
            cols,
        ))
    }

    /// Each row consists of M, one default idiosyncratic shock per survivor,
    /// then one recovery idiosyncratic shock per survivor. Fully defaulted
    /// portfolios have zero columns. Rows need not be IID or even distinct.
    pub fn from_paths(
        as_of: Date,
        names: &[TranchePoolName<'a>],
        survivor_models: &[GaussianSpotRecovery],
        paths: &[Vec<f64>],
    ) -> Result<Self> {
        let (mut panel, cols) = Self::panel(as_of, names, survivor_models, paths.len())?;
        for row in paths {
            if row.len() != cols {
                return Err(TrancheError::Shape);
            }
            panel.add_path(survivor_models, row)?;
        }
        Ok(panel)
    }

    /// Native Philox4x32-10 / Box–Muller normals, keyed by (path, block of
    /// four columns). This is not a request to reproduce QuantLib's Sobol seed.
    pub fn philox(
        as_of: Date,
        names: &[TranchePoolName<'a>],
        survivor_models: &[GaussianSpotRecovery],
        path_count: usize,
        seed: u64,
    ) -> Result<Self> {
        let (mut panel, cols) = Self::panel(as_of, names, survivor_models, path_count)?;
        if cols == 0 {
            return Ok(panel);
        }
        u32::try_from((cols - 1) / 4).map_err(|_| TrancheError::Numerical)?;
        let n = u64::try_from(path_count).map_err(|_| TrancheError::Numerical)?;
        let mut row = Vec::new();
        row.try_reserve_exact(cols)
            .map_err(|_| TrancheError::Numerical)?;
        row.resize(cols, 0.);
        let rng = PhiloxRng::new(seed);
        for i in 0..n {
            for (j, chunk) in row.chunks_mut(4).enumerate() {
                chunk.copy_from_slice(&rng.normal4(i, j as u32)[..chunk.len()]);
            }
            panel.add_path(survivor_models, &row)?;
        }
        Ok(panel)
    }

    fn add_path(&mut self, models: &[GaussianSpotRecovery], row: &[f64]) -> Result<()> {
        let n = models.len();
        let (f, noise) = row.split_at(row.len() - 2 * n);
        for (j, (model, w)) in models.iter().zip(self.state.survivor_weights()).enumerate() {
            let mark = model.sample(f, noise[j], noise[n + j])?;
            // Monotone coordinates: log(PD) for the lower half, −log(survival)
            // for the upper. Neither side rounds through a unit probability.
            let y = mark.default_latent();
            let default_cut = if y <= 0. {
                normal_log_cdf(y)
            } else {
                -normal_log_cdf(-y)
            };
            self.marks.push(Mark {
                default_cut,
                latent: y,
                lgd: mark.loss_given_default(),
                recovered: w * mark.recovery(),
            });
        }
        Ok(())
    }

    pub fn history(&self) -> &TrancheHistory {
        self.state.history()
    }
    pub fn survivor_indices(&self) -> &[usize] {
        self.state.survivor_indices()
    }
    pub fn path_count(&self) -> usize {
        self.paths
    }

    fn visit(
        &self,
        date: Date,
        track_balance: bool,
        mut f: impl FnMut(LossSum<f64>, f64) -> Result<()>,
    ) -> Result<()> {
        let mut cuts = self.state.survivor_hazards(date)?;
        for h in &mut cuts {
            *h = hazard_cut(*h)?;
        }
        let n = cuts.len();
        for path in 0..self.paths {
            let start = path * n;
            let mut s = LossSum::zero();
            let mut retained = LossSum::zero().add(self.state.observed_face());
            for ((m, &cut), weight) in self.marks[start..start + n]
                .iter()
                .zip(&cuts)
                .zip(self.state.survivor_weights())
            {
                if cut != f64::NEG_INFINITY && m.default_cut <= cut {
                    let hi = weight * m.lgd;
                    let lo = if m.lgd == 1. {
                        -m.recovered
                    } else {
                        weight.mul_add(m.lgd, -hi)
                    };
                    s = s.add_mark(LossSum { hi, lo });
                    if track_balance {
                        retained = retained.add(m.recovered);
                    }
                } else if track_balance {
                    retained = retained.add(weight);
                }
            }
            f(s, retained.value())?;
        }
        Ok(())
    }

    /// Additional pool loss, in input path order; excludes historical
    /// write-downs already recorded in history(). No mean substitution.
    pub fn path_losses(&self, date: Date) -> Result<Vec<f64>> {
        self.path_layer_losses(date, 0., 1.)
    }

    /// Apply the layer before rounding each path's portfolio total. In a thin
    /// tranche this need not equal capping already-rounded path_losses().
    pub fn path_layer_losses(&self, date: Date, a: f64, d: f64) -> Result<Vec<f64>> {
        checked_strikes(a, d)?;
        if date < self.reference_date() {
            return Err(TrancheError::Date);
        }
        let mut sample = Vec::new();
        sample
            .try_reserve_exact(self.paths)
            .map_err(|_| TrancheError::Numerical)?;
        self.visit(date, false, |s, _| {
            sample.push(s.layer(a, d)?);
            Ok(())
        })?;
        Ok(sample)
    }
}
impl TrancheLossLaw<f64> for DatedSpotLossPool<'_> {
    fn reference_date(&self) -> Date {
        self.history().as_of()
    }
    fn expected_layer_loss(&self, date: Date, a: f64, d: f64) -> Result<f64> {
        self.expected_layer_loss_and_balance(date, a, d)
            .map(|p| p.0)
    }
    fn expected_layer_loss_and_balance(&self, date: Date, a: f64, d: f64) -> Result<(f64, f64)> {
        checked_strikes(a, d)?;
        if date < self.reference_date() {
            return Err(TrancheError::Date);
        }
        if a == d || date == self.reference_date() || self.survivor_indices().is_empty() {
            return Ok((0., d - a));
        }
        let (mut loss, mut balance) = (LossSum::zero(), LossSum::zero());
        self.visit(date, d == 1., |s, retained| {
            let (l, b) = s.layer_and_balance(a, d)?;
            let b = if d == 1. { retained.min(d - a) } else { b };
            loss = loss.add(l);
            balance = balance.add(b);
            Ok(())
        })?;
        let n = self.paths as f64;
        Ok((loss.value() / n, balance.value() / n))
    }
}
