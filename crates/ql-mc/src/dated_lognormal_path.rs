//! Joint lognormal increments for deterministic payout-measure carry and
//! Black variance term structures. Fixing dates need not be model knots.
mod sampling;
use crate::{CorrelationRootKind, MultiAssetMcError, SampleError, dated_path_root};
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{
    DatedEquityIndex, DatedEquityMarketError, EquityDiscountCurve, EquityVarianceCurve,
};
use ql_math::brownian_bridge::{
    corridor_cell_log_survival, single_cell_log_survival, wedge_2d_cell_log_survival,
};
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1};
use ql_time::{Date, DayCounter};
pub use sampling::*;
use std::collections::{BTreeSet, HashSet};
use thiserror::Error;

pub type EquityMatrix = Vec<Vec<f64>>;

#[derive(Clone, Copy, Debug)]
pub struct EquityPathAsset<'a> {
    pub index: &'a DatedEquityIndex,
    pub quote_unit: &'a str,
    pub spot: f64,
    /// Effective yield discount factors under the same pricing measure as
    /// funding. Forward growth is their ratio to funding. No FX conversion
    /// or discrete cash-dividend model is inferred from an index name.
    pub carry: &'a EquityDiscountCurve,
    pub variance: &'a EquityVarianceCurve,
}
#[derive(Clone, Copy, Debug)]
pub enum EquityCovariance<'a> {
    /// Instantaneous correlation through each date (inclusive). Variance
    /// curves must share a clock, or be proportional to elapsed civil days.
    CommonClock(&'a [(Date, EquityMatrix)]),
    /// Interpolate each marginal variance linearly within each civil day.
    /// This also works for different clocks; the budget limits calendar days.
    CalendarDays {
        correlations: &'a [(Date, EquityMatrix)],
        max_days: usize,
    },
    /// Actual integrated covariance in squared log-return units per future
    /// observation interval, *not* instantaneous correlations or annual vols.
    Integrated(&'a [(Date, EquityMatrix)]),
}

#[derive(Clone, Debug, PartialEq, Error)]
pub enum EquityPathError {
    #[error("inconsistent path or market dimensions")]
    Shape,
    #[error("invalid observation dates or curve coverage")]
    Dates,
    #[error("invalid asset identity, units or positive spot")]
    Asset,
    #[error("incompatible variance clocks: supply joint covariance or a common interpolation rule")]
    Clock,
    #[error("invalid or inconsistent joint covariance")]
    Covariance,
    #[error("invalid sampling configuration or path budget")]
    Sampling,
    #[error("unrepresentable lognormal path or statistic")]
    Numerical,
    #[error(transparent)]
    Curve(#[from] DatedEquityMarketError),
    #[error(transparent)]
    Driver(#[from] MultiAssetMcError),
    #[error(transparent)]
    Moments(#[from] SampleError),
}
type Result<T> = std::result::Result<T, EquityPathError>;

/// One independent time cell; each row of loadings multiplies independent
/// unit normal coordinates (its squared norm equals the integrated variance).
#[derive(Clone, Debug)]
pub struct EquityGaussianCell {
    end: Date,
    observation: usize,
    forward_log: Vec<f64>,
    forward_low: Vec<f64>,
    variance: Vec<f64>,
    loadings: EquityMatrix,
}
impl EquityGaussianCell {
    pub fn end(&self) -> Date {
        self.end
    }
    pub fn observation_index(&self) -> usize {
        self.observation
    }
    pub fn log_forward_growth(&self) -> &[f64] {
        &self.forward_log
    }
    pub fn variance(&self) -> &[f64] {
        &self.variance
    }
    pub fn loadings(&self) -> &[Vec<f64>] {
        &self.loadings
    }
}
#[derive(Clone, Debug)]
pub struct DatedLognormalPath {
    as_of: Date,
    dates: Vec<Date>,
    assets: Vec<(DatedEquityIndex, String)>,
    spots: Vec<f64>,
    cells: Vec<EquityGaussianCell>,
    stochastic: bool,
}
fn integrated_loadings(
    m: &[Vec<f64>],
    dv: &[f64],
    kind: CorrelationRootKind,
) -> Result<EquityMatrix> {
    if m.len() != dv.len() {
        return Err(EquityPathError::Shape);
    }
    for (i, &v) in dv.iter().enumerate() {
        let &raw = m[i].get(i).ok_or(EquityPathError::Shape)?;
        if !raw.is_finite()
            || raw < 0.
            || (raw == 0.) != (v == 0.)
            || (raw != v && (raw - v).abs() / v.max(raw) > 64. * f64::EPSILON)
        {
            return Err(EquityPathError::Covariance);
        }
    }
    let mut a = dated_path_root::factor_covariance(m, kind)?;
    for (i, &v) in dv.iter().enumerate() {
        let raw = m[i][i];
        if v != raw {
            let ratio = v.sqrt() / raw.sqrt();
            for x in &mut a[i] {
                *x *= ratio;
            }
        }
    }
    Ok(a)
}
fn common_clock(a: &[&EquityVarianceCurve]) -> bool {
    a.iter().all(|x| x.clock().is_linear_in_days())
        || a.iter().all(|x| {
            // Only clocks known to be nondecreasing from a fixed origin.
            // E.g. Actual/365L can *decrease* at the first included leap day.
            matches!(
                x.clock(),
                DayCounter::ActActIsda
                    | DayCounter::Act365NoLeap
                    | DayCounter::Business252(_)
                    | DayCounter::Thirty360Euro
                    | DayCounter::Thirty365
                    | DayCounter::ActActIsmaSchedule(_)
            ) && x.clock() == a[0].clock()
                && x.reference_date() == a[0].reference_date()
        })
}

// A checked integrated quotation already has raw-unit loadings. An
// instantaneous quotation has a unit root shared by every cell in its slab.
enum CellFactors<'a> {
    Integrated {
        quote: &'a EquityMatrix,
        root: EquityMatrix,
    },
    Instantaneous {
        quote: &'a EquityMatrix,
        root: &'a EquityMatrix,
    },
}
fn wide_std_dev(x: f64) -> Wide {
    if x == 0. {
        return Wide::ZERO;
    }
    let r = Wide::from_f64(x.sqrt());
    (r + Wide::from_f64(x) / r) * 0.5
}

impl CellFactors<'_> {
    fn loadings(self, variance: &[f64]) -> EquityMatrix {
        match self {
            Self::Integrated { root, .. } => root,
            Self::Instantaneous { root, .. } => {
                let mut a = root.clone();
                for (row, &v) in a.iter_mut().zip(variance) {
                    let sd = v.sqrt();
                    for x in row {
                        *x *= sd;
                    }
                }
                a
            }
        }
    }

    fn accumulate(self, sums: &mut [Vec<Wide>], v: &[f64]) {
        let quote = match self {
            Self::Integrated { quote, .. } | Self::Instantaneous { quote, .. } => quote,
        };
        let units: Vec<_> = v
            .iter()
            .enumerate()
            .map(|(i, &v)| match self {
                Self::Integrated { .. } if v == quote[i][i] => Wide::from_f64(1.),
                Self::Integrated { .. } => wide_std_dev(v) / wide_std_dev(quote[i][i]),
                Self::Instantaneous { .. } => wide_std_dev(v),
            })
            .collect();
        for (i, row) in sums.iter_mut().enumerate() {
            row[i] = row[i] + Wide::from_f64(v[i]);
            for (j, sum) in row[..i].iter_mut().enumerate() {
                // Use the actual submitted covariance, not the Gram of rounded
                // path shocks (a tiny FX loading can vanish before multiplying a large stock loading).
                *sum = *sum + units[i] * units[j] * quote[i][j];
            }
        }
    }
}

// The stochastic path and closed-form claims must use the same joint clock,
// interval cuts and PSD validation. Only the path needs simulated loadings.
fn covariance_cells(
    as_of: Date,
    dates: &[Date],
    variances: &[&EquityVarianceCurve],
    covariance: EquityCovariance<'_>,
    kind: CorrelationRootKind,
    mut emit: impl FnMut(Date, Date, usize, Vec<f64>, CellFactors<'_>) -> Result<()>,
) -> Result<()> {
    let n = variances.len();
    if n == 0 {
        return Err(EquityPathError::Shape);
    }
    if dates.is_empty() || dates[0] < as_of || dates.windows(2).any(|w| w[0] >= w[1]) {
        return Err(EquityPathError::Dates);
    }
    let last = dates[dates.len() - 1];
    let positive = &dates[dates.partition_point(|&d| d == as_of)..];
    let mut ends: BTreeSet<_> = positive.iter().copied().collect();
    let mut roots = Vec::new();
    let mut through = Vec::new();
    match covariance {
        EquityCovariance::Integrated(m) => {
            if !m.iter().map(|(d, _)| d).eq(positive.iter()) {
                return Err(EquityPathError::Dates);
            }
        }
        EquityCovariance::CommonClock(m)
        | EquityCovariance::CalendarDays {
            correlations: m, ..
        } => {
            if last > as_of && (m.is_empty() || m[m.len() - 1].0 < last)
                || m.windows(2).any(|w| w[0].0 >= w[1].0)
            {
                return Err(EquityPathError::Dates);
            }
            for (d, c) in m {
                through.push(*d);
                if c.len() != n {
                    return Err(EquityPathError::Shape);
                }
                roots.push(dated_path_root::factor(c, kind)?);
                if *d > as_of && *d < last {
                    ends.insert(*d);
                }
            }
            if let EquityCovariance::CalendarDays { max_days, .. } = covariance {
                let days = i64::from(last.days()) - i64::from(as_of.days());
                if days as u64 > max_days as u64 {
                    return Err(EquityPathError::Sampling);
                }
                for k in 1..days {
                    ends.insert(Date::from_days((i64::from(as_of.days()) + k) as i32));
                }
            } else if last > as_of && !common_clock(variances) {
                return Err(EquityPathError::Clock);
            }
            for a in variances {
                ends.extend(
                    a.knot_dates()
                        .iter()
                        .copied()
                        .filter(|&d| as_of < d && d < last),
                );
            }
        }
    }
    if ends
        .len()
        .checked_mul(n)
        .is_none_or(|v| v > isize::MAX as usize / 8)
    {
        return Err(EquityPathError::Shape);
    }

    let mut prev = as_of;
    for (k, end) in ends.into_iter().enumerate() {
        let variance = variances
            .iter()
            .map(|v| v.variance_increment(prev, end))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let factors = match covariance {
            EquityCovariance::Integrated(m) => CellFactors::Integrated {
                quote: &m[k].1,
                root: integrated_loadings(&m[k].1, &variance, kind)?,
            },
            EquityCovariance::CommonClock(m)
            | EquityCovariance::CalendarDays {
                correlations: m, ..
            } => {
                let j = through.partition_point(|&x| x < end);
                CellFactors::Instantaneous {
                    quote: &m[j].1,
                    root: &roots[j],
                }
            }
        };

        emit(
            prev,
            end,
            dates.partition_point(|&x| x < end),
            variance,
            factors,
        )?;
        prev = end;
    }
    Ok(())
}

fn read_covariance(sums: &[Vec<Wide>]) -> Result<EquityMatrix> {
    let n = sums.len();
    let mut out = vec![vec![0.; n]; n];
    for (i, row) in sums.iter().enumerate() {
        for (j, x) in row[..=i].iter().enumerate() {
            let v = x.to_f64();
            if !v.is_finite() {
                return Err(EquityPathError::Numerical);
            }
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    Ok(out)
}

/// Integrated log-return covariance per observation interval, without
/// any asset levels, funding assumptions or path draws.
pub fn integrated_equity_covariance(
    as_of: Date,
    dates: &[Date],
    variances: &[&EquityVarianceCurve],
    covariance: EquityCovariance<'_>,
) -> Result<Vec<EquityMatrix>> {
    let n = variances.len();
    let mut sums = Vec::new();
    let mut out = Vec::new();
    covariance_cells(
        as_of,
        dates,
        variances,
        covariance,
        CorrelationRootKind::Cholesky,
        |_, end, i, v, a| {
            // Allocate an accumulator only after the supplied grid/shape is validated.
            if sums.is_empty() {
                sums = (1..=n).map(|width| vec![Wide::ZERO; width]).collect();
            }
            a.accumulate(&mut sums, &v);
            if end == dates[i] {
                out.push(read_covariance(&sums)?);
                for row in &mut sums {
                    row.fill(Wide::ZERO);
                }
            }
            Ok(())
        },
    )?;
    if dates[0] == as_of {
        out.insert(0, vec![vec![0.; n]; n]);
    }
    Ok(out)
}

impl DatedLognormalPath {
    /// Resolve increments once. Time-major shocks follow all positive-time
    /// cell ends, including otherwise unobserved volatility/correlation knots.
    pub fn new(
        as_of: Date,
        dates: &[Date],
        discount: &EquityDiscountCurve,
        assets: &[EquityPathAsset<'_>],
        covariance: EquityCovariance<'_>,
        kind: CorrelationRootKind,
    ) -> Result<Self> {
        let n = assets.len();
        if n == 0 {
            return Err(EquityPathError::Shape);
        }
        let mut ids = HashSet::with_capacity(n);
        if assets.iter().any(|a| {
            !a.spot.is_finite()
                || a.spot <= 0.
                || a.quote_unit.trim().is_empty()
                || !ids.insert(a.index.name())
        }) {
            return Err(EquityPathError::Asset);
        }
        let mut cells = Vec::new();
        let mut stochastic = false;
        let variances = assets.iter().map(|a| a.variance).collect::<Vec<_>>();
        covariance_cells(
            as_of,
            dates,
            &variances,
            covariance,
            kind,
            |prev, end, observation, variance, factors| {
                let loadings = factors.loadings(&variance);
                let fund = discount.log_discount_change(prev, end)?;
                let mut forward_log = Vec::with_capacity(n);
                let mut forward_low = Vec::with_capacity(n);
                for a in assets {
                    let q = a.carry.log_discount_change(prev, end)?;
                    let g = q - fund;
                    if !g.is_finite() {
                        return Err(EquityPathError::Numerical);
                    }
                    forward_log.push(g);
                    forward_low.push(if q.abs() >= fund.abs() {
                        (q - g) - fund
                    } else {
                        (-fund - g) + q
                    });
                }
                stochastic |= variance.iter().any(|&v| v > 0.);
                cells.push(EquityGaussianCell {
                    end,
                    observation,
                    forward_log,
                    forward_low,
                    variance,
                    loadings,
                });
                Ok(())
            },
        )?;
        Ok(Self {
            as_of,
            dates: dates.to_vec(),
            assets: assets
                .iter()
                .map(|a| (a.index.clone(), a.quote_unit.to_owned()))
                .collect(),
            spots: assets.iter().map(|a| a.spot).collect(),
            cells,
            stochastic,
        })
    }
    pub fn as_of(&self) -> Date {
        self.as_of
    }
    pub fn assets(&self) -> &[(DatedEquityIndex, String)] {
        &self.assets
    }
    pub fn spots(&self) -> &[f64] {
        &self.spots
    }
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
    pub fn cells(&self) -> &[EquityGaussianCell] {
        &self.cells
    }
    pub fn normal_count(&self) -> usize {
        self.spots.len() * self.cells.len()
    }
    pub fn is_deterministic(&self) -> bool {
        !self.stochastic
    }

    /// Integrated log-return covariance *since the previous observation*.
    pub fn covariance(&self, observation: usize) -> Result<EquityMatrix> {
        if observation >= self.dates.len() {
            return Err(EquityPathError::Shape);
        }
        let n = self.spots.len();
        let mut cov = vec![vec![0.; n]; n];
        let start = self.cells.partition_point(|c| c.observation < observation);
        let end = self.cells.partition_point(|c| c.observation <= observation);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = Wide::ZERO;
                for c in &self.cells[start..end] {
                    if i == j {
                        sum = sum + Wide::from_f64(c.variance[i]);
                    } else {
                        for (&x, &y) in c.loadings[i].iter().zip(&c.loadings[j]) {
                            sum = sum + Wide::from_f64(x) * y;
                        }
                    }
                }
                let v = sum.to_f64();
                if !v.is_finite() {
                    return Err(EquityPathError::Numerical);
                }
                cov[i][j] = v;
                cov[j][i] = v;
            }
        }
        Ok(cov)
    }

    /// Fill one time-major row of *log changes* for every observation. An
    /// observation on as_of occupies a zero row but consumes no normal.
    pub fn log_increments(&self, z: &[f64], out: &mut [f64]) -> Result<()> {
        self.fill(z, &[], out, &mut vec![0.; self.spots.len()])
    }
    fn fill(&self, z: &[f64], residual: &[f64], out: &mut [f64], low: &mut [f64]) -> Result<()> {
        let n = self.spots.len();
        if z.len() != self.normal_count()
            || (!residual.is_empty() && residual.len() != z.len())
            || low.len() != n
            || self.dates.len().checked_mul(n) != Some(out.len())
        {
            return Err(EquityPathError::Shape);
        }
        if z.iter().any(|z| !z.is_finite()) {
            return Err(EquityPathError::Numerical);
        }
        out.fill(0.);
        let mut prev = None;
        for (k, (c, shocks)) in self.cells.iter().zip(z.chunks_exact(n)).enumerate() {
            if prev != Some(c.observation) {
                low.fill(0.);
                prev = Some(c.observation);
            }
            let step = &mut out[c.observation * n..(c.observation + 1) * n];
            for i in 0..n {
                // Carry, drift and Gaussian shock can each cancel a
                // different term. Never round their partial sum into a mark.
                let mut add = |x: f64| {
                    let h = step[i] + x;
                    low[i] += if step[i].abs() >= x.abs() {
                        (step[i] - h) + x
                    } else {
                        (x - h) + step[i]
                    };
                    step[i] = h;
                };
                add(c.forward_log[i]);
                add(c.forward_low[i]);
                add(-0.5 * c.variance[i]);
                let mut apply = |shocks: &[f64]| {
                    for (&a, &z) in c.loadings[i].iter().zip(shocks) {
                        let az = a * z;
                        add(az);
                        add(a.mul_add(z, -az));
                    }
                };
                apply(shocks);
                if !residual.is_empty() {
                    apply(&residual[k * n..]);
                }
                if c.end == self.dates[c.observation] {
                    step[i] += low[i];
                }
            }
        }
        if out.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(EquityPathError::Numerical)
        }
    }
}

impl DatedLognormalPath {
    /// Replay one set of supplied independent shocks, retaining their identity for contrasts.
    pub fn scenario<'a>(
        &'a self,
        z: &'a [f64],
        out: &'a mut [f64],
    ) -> Result<EquityPathScenario<'a>> {
        self.scenario_with_residual(z, &[], out, &mut vec![0.; self.spots.len()])
    }

    pub(crate) fn scenario_with_residual<'a>(
        &'a self,
        z: &'a [f64],
        residual: &'a [f64],
        out: &'a mut [f64],
        low: &mut [f64],
    ) -> Result<EquityPathScenario<'a>> {
        self.fill(z, residual, out, low)?;
        Ok(EquityPathScenario {
            residual,
            market: self,
            inc: out,
            z,
        })
    }
}

/// Continuous log-spot barrier orientation relative to `as_of` spot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EquityBarrierDirection {
    /// Breach occurs when cumulative log-return `ln(S(t) / S(as_of)) >= log_barrier`.
    Up,
    /// Breach occurs when cumulative log-return `ln(S(t) / S(as_of)) <= log_barrier`.
    Down,
}

/// Conditional continuous-monitoring survival and hitting probabilities across
/// the resolved path cells given simulated cell endpoints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeBarrierProbabilities {
    pub survival: f64,
    pub hit: f64,
}

/// Market observation rows with their joint process. For ranked claims use
/// relative log changes: subtracting two separately rounded log marks can
/// spuriously tie even when one asset outperforms on every sample path.
#[derive(Clone, Copy, Debug)]
pub struct EquityPathScenario<'a> {
    market: &'a DatedLognormalPath,
    inc: &'a [f64],
    z: &'a [f64],
    residual: &'a [f64],
}
impl<'a> EquityPathScenario<'a> {
    pub fn market(self) -> &'a DatedLognormalPath {
        self.market
    }
    pub fn increments(self) -> &'a [f64] {
        self.inc
    }
    /// Log growth of asset i minus asset j over a half-open range of observation rows.
    pub fn log_contrast(self, rows: std::ops::Range<usize>, i: usize, j: usize) -> Result<Wide> {
        let p = self.market;
        let n = p.spots.len();
        if rows.start > rows.end || rows.end > p.dates.len() || i >= n || j >= n {
            return Err(EquityPathError::Shape);
        }
        let start = p.cells.partition_point(|c| c.observation < rows.start);
        let end = p.cells.partition_point(|c| c.observation < rows.end);
        let of = Wide::from_f64;
        let mut sum = Wide::ZERO;
        for (k, (c, z)) in p.cells[start..end]
            .iter()
            .zip(self.z[start * n..end * n].chunks_exact(n))
            .enumerate()
        {
            // Cancel common drift and shock coefficients *before* rounding,
            // not after applying the two nearly identical Gaussian rows.
            let d = (of(c.forward_log[i]) - of(c.forward_log[j]))
                + (of(c.forward_low[i]) - of(c.forward_low[j]));
            sum = sum + d - (of(c.variance[i]) - of(c.variance[j])) * 0.5;
            let mut apply = |shocks: &[f64]| {
                for ((&a, &b), &v) in c.loadings[i].iter().zip(&c.loadings[j]).zip(shocks) {
                    sum = sum + (of(a) - of(b)) * v;
                }
            };
            apply(z);
            if !self.residual.is_empty() {
                apply(&self.residual[(start + k) * n..]);
            }
        }
        Ok(sum)
    }

    fn cell_log_step(&self, k: usize, c: &EquityGaussianCell, asset: usize) -> Wide {
        let n = self.market.spots.len();
        let mut dx = (Wide::from_f64(c.forward_log[asset]) + Wide::from_f64(c.forward_low[asset]))
            - Wide::from_f64(c.variance[asset]) * 0.5;
        for (&load, &zv) in c.loadings[asset].iter().zip(&self.z[k * n..(k + 1) * n]) {
            dx = dx + Wide::from_f64(load) * zv;
        }
        if !self.residual.is_empty() {
            for (&load, &rv) in c.loadings[asset]
                .iter()
                .zip(&self.residual[k * n..(k + 1) * n])
            {
                dx = dx + Wide::from_f64(load) * rv;
            }
        }
        dx
    }

    fn prepare_bridge_window(
        &self,
        rows: &std::ops::Range<usize>,
        asset: usize,
    ) -> Result<(usize, usize, Wide)> {
        let p = self.market;
        if rows.start >= rows.end || rows.end > p.dates.len() || asset >= p.spots.len() {
            return Err(EquityPathError::Shape);
        }
        let start_cell = p.cells.partition_point(|c| c.observation < rows.start);
        let end_cell = p.cells.partition_point(|c| c.observation < rows.end);
        let mut x_curr = Wide::ZERO;
        for (k, c) in p.cells[..start_cell].iter().enumerate() {
            x_curr = x_curr + self.cell_log_step(k, c, asset);
        }
        Ok((start_cell, end_cell, x_curr))
    }

    /// Conditional continuous-monitoring survival and hitting probabilities for
    /// `asset` across the observation window `rows` given simulated cell
    /// endpoints. Within each resolved [`EquityGaussianCell`], log-spot drift
    /// is assumed affine in the asset's integrated variance clock so pinned
    /// intra-cell Brownian bridges are drift-invariant and invariant under
    /// Girsanov drift shifts ([`crate::DatedGaussianTilt`],
    /// [`crate::DatedGaussianMixture`]).
    pub fn log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        direction: EquityBarrierDirection,
        log_barrier: f64,
    ) -> Result<BridgeBarrierProbabilities> {
        let (start_cell, end_cell, mut x_curr) = self.prepare_bridge_window(&rows, asset)?;
        if !log_barrier.is_finite() {
            return Err(EquityPathError::Numerical);
        }

        let b = Wide::from_f64(log_barrier);
        let clearance = |x: Wide| match direction {
            EquityBarrierDirection::Up => b - x,
            EquityBarrierDirection::Down => x - b,
        };
        let mut d_prev = clearance(x_curr);
        if d_prev.hi <= 0. {
            return Ok(BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0,
            });
        }

        let mut total_log_surv = Wide::ZERO;
        for (offset, c) in self.market.cells[start_cell..end_cell].iter().enumerate() {
            let x_next = x_curr + self.cell_log_step(start_cell + offset, c, asset);
            let d_next = clearance(x_next);
            if d_next.hi <= 0. {
                return Ok(BridgeBarrierProbabilities {
                    survival: 0.0,
                    hit: 1.0,
                });
            }
            let dv = c.variance[asset];
            if dv > 0. {
                total_log_surv =
                    total_log_surv + single_cell_log_survival(d_prev, d_next, Wide::from_f64(dv));
            }
            x_curr = x_next;
            d_prev = d_next;
        }

        Ok(bridge_probabilities_from_log_survival(total_log_surv))
    }

    /// Conditional continuous-monitoring corridor survival (`lower < X(t) < upper`
    /// throughout `rows`) and hitting (`X(t) <= lower` or `X(t) >= upper`)
    /// probabilities for `asset` given simulated cell endpoints, evaluated via
    /// Jacobi-theta modular duality (Kelvin reflection series for `H^2 / dv >= pi`
    /// and Fourier sin-eigenfunction dual for `H^2 / dv < pi`).
    ///
    /// Within each resolved [`EquityGaussianCell`], log-spot drift is assumed
    /// affine in the asset's integrated variance clock so pinned intra-cell
    /// Brownian bridges are drift-invariant and invariant under Girsanov drift
    /// shifts ([`crate::DatedGaussianTilt`], [`crate::DatedGaussianMixture`]).
    ///
    /// Returns [`EquityPathError::Shape`] for invalid `rows` or `asset`, and
    /// [`EquityPathError::Numerical`] if either barrier is non-finite or
    /// `lower_log_barrier >= upper_log_barrier`. Exact endpoint ties at either
    /// barrier count as a breach (`survival = 0.0`, `hit = 1.0`).
    pub fn double_log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        lower_log_barrier: f64,
        upper_log_barrier: f64,
    ) -> Result<BridgeBarrierProbabilities> {
        let (start_cell, end_cell, mut x_curr) = self.prepare_bridge_window(&rows, asset)?;
        if !lower_log_barrier.is_finite()
            || !upper_log_barrier.is_finite()
            || lower_log_barrier >= upper_log_barrier
        {
            return Err(EquityPathError::Numerical);
        }
        let b_low = Wide::from_f64(lower_log_barrier);
        let b_up = Wide::from_f64(upper_log_barrier);
        let h_width = b_up - b_low;
        if h_width.hi <= 0. {
            return Err(EquityPathError::Numerical);
        }

        let mut d_low_prev = x_curr - b_low;
        let mut d_up_prev = b_up - x_curr;
        if d_low_prev.hi <= 0. || d_up_prev.hi <= 0. {
            return Ok(BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0,
            });
        }

        let mut total_log_surv = Wide::ZERO;
        for (offset, c) in self.market.cells[start_cell..end_cell].iter().enumerate() {
            let dx = self.cell_log_step(start_cell + offset, c, asset);
            let x_next = x_curr + dx;
            let d_low_next = x_next - b_low;
            let d_up_next = b_up - x_next;
            if d_low_next.hi <= 0. || d_up_next.hi <= 0. {
                return Ok(BridgeBarrierProbabilities {
                    survival: 0.0,
                    hit: 1.0,
                });
            }
            let dv_f = c.variance[asset];
            if dv_f > 0. {
                let log_surv_cell = corridor_cell_log_survival(
                    d_low_prev,
                    d_up_prev,
                    d_low_next,
                    d_up_next,
                    h_width,
                    dx,
                    Wide::from_f64(dv_f),
                );
                total_log_surv = total_log_surv + log_surv_cell;
            }
            x_curr = x_next;
            d_low_prev = d_low_next;
            d_up_prev = d_up_next;
        }

        Ok(bridge_probabilities_from_log_survival(total_log_surv))
    }

    /// Conditional continuous-monitoring survival and hitting probabilities against
    /// a piecewise-linear (exponentially curved in spot, Kunitomo & Ikeda 1992)
    /// log-barrier connecting `start_log_barrier` at the start of `rows` to
    /// `row_log_barriers[offset]` at each observation row in `rows`. Internal
    /// knots use integrated variance, or elapsed days for a zero-variance row.
    /// An observation at valuation checks both the starting and row barriers.
    pub fn curved_log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        direction: EquityBarrierDirection,
        start_log_barrier: f64,
        row_log_barriers: &[f64],
    ) -> Result<BridgeBarrierProbabilities> {
        self.curved_bridge(
            rows,
            asset,
            direction,
            start_log_barrier,
            row_log_barriers,
            None,
        )
    }

    /// Conditional continuous-monitoring survival and hitting probabilities inside a
    /// parallel piecewise-linear (exponentially curved, Kunitomo & Ikeda 1992)
    /// log-spot corridor `(lower(t), lower(t) + corridor_log_width)` across `rows`.
    /// Both edges follow the clock of [`Self::curved_log_barrier_probabilities`].
    pub fn curved_double_log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        start_lower_log_barrier: f64,
        row_lower_log_barriers: &[f64],
        corridor_log_width: f64,
    ) -> Result<BridgeBarrierProbabilities> {
        self.curved_bridge(
            rows,
            asset,
            EquityBarrierDirection::Down,
            start_lower_log_barrier,
            row_lower_log_barriers,
            Some(corridor_log_width),
        )
    }

    fn curved_bridge(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        direction: EquityBarrierDirection,
        start_barrier: f64,
        row_barriers: &[f64],
        width: Option<f64>,
    ) -> Result<BridgeBarrierProbabilities> {
        let (mut cell_idx, end_cell, mut x) = self.prepare_bridge_window(&rows, asset)?;
        if row_barriers.len() != rows.len() {
            return Err(EquityPathError::Shape);
        }
        if !start_barrier.is_finite()
            || !row_barriers.iter().all(|b| b.is_finite())
            || width.is_some_and(|w| !w.is_finite() || w <= 0.)
        {
            return Err(EquityPathError::Numerical);
        }

        let width = width.map(Wide::from_f64);
        let clearance = |x: Wide, b: Wide| match direction {
            EquityBarrierDirection::Up => b - x,
            EquityBarrierDirection::Down => x - b,
        };
        let breached = |d: Wide| d.hi <= 0. || width.is_some_and(|w| (w - d).hi <= 0.);
        let hit = BridgeBarrierProbabilities {
            survival: 0.,
            hit: 1.,
        };
        let mut barrier = Wide::from_f64(start_barrier);
        let mut d_prev = clearance(x, barrier);
        if breached(d_prev) {
            return Ok(hit);
        }

        let cells = &self.market.cells;
        let mut total_log_surv = Wide::ZERO;
        for (row, &end) in rows.zip(row_barriers) {
            let count = cells[cell_idx..end_cell].partition_point(|c| c.observation == row);
            let start = barrier;
            barrier = Wide::from_f64(end);
            if count == 0 {
                // A valuation-date observation moves the barrier without a diffusion step.
                d_prev = clearance(x, barrier);
                if breached(d_prev) {
                    return Ok(hit);
                }
                continue;
            }

            let segment = &cells[cell_idx..cell_idx + count];
            let mut variance = Wide::ZERO;
            if count > 1 {
                for c in segment {
                    variance = variance + Wide::from_f64(c.variance[asset]);
                }
            }
            let mut accumulated = Wide::ZERO;
            for (sub, c) in segment.iter().enumerate() {
                x = x + self.cell_log_step(cell_idx + sub, c, asset);
                let dv = c.variance[asset];
                let next = if sub + 1 == count {
                    barrier
                } else if !variance.is_zero() {
                    accumulated = accumulated + Wide::from_f64(dv);
                    start + (barrier - start) * (accumulated / variance)
                } else {
                    let origin = if row == 0 {
                        self.market.as_of
                    } else {
                        self.market.dates[row - 1]
                    };
                    let elapsed =
                        |date: Date| (i64::from(date.days()) - i64::from(origin.days())) as f64;
                    start + (barrier - start) * (elapsed(c.end) / elapsed(self.market.dates[row]))
                };
                let d_next = clearance(x, next);
                if breached(d_next) {
                    return Ok(hit);
                }
                if dv > 0. {
                    let dv = Wide::from_f64(dv);
                    let log_surv = if let Some(h) = width {
                        corridor_cell_log_survival(
                            d_prev,
                            h - d_prev,
                            d_next,
                            h - d_next,
                            h,
                            d_next - d_prev,
                            dv,
                        )
                    } else {
                        single_cell_log_survival(d_prev, d_next, dv)
                    };
                    total_log_surv = total_log_surv + log_surv;
                }
                d_prev = d_next;
            }
            cell_idx += count;
        }
        Ok(bridge_probabilities_from_log_survival(total_log_surv))
    }

    /// Conditional continuous-monitoring joint survival (neither asset breaches its
    /// barrier throughout `rows`) and union hitting (at least one asset breaches or
    /// ties its barrier) probabilities for a pair of correlated assets `assets`,
    /// evaluated via the Iyengar (1985) / Metzler (2010) planar-wedge Fourier–Bessel
    /// and Carslaw–Sommerfeld dual 2D Brownian-bridge laws.
    ///
    /// Assumes intra-cell log-spot drifts and instantaneous cross-covariance are
    /// constant with respect to the cell variance clock (`c.loadings[a0] · c.loadings[a1]`).
    pub fn two_asset_log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        assets: [usize; 2],
        directions: [EquityBarrierDirection; 2],
        log_barriers: [f64; 2],
    ) -> Result<BridgeBarrierProbabilities> {
        let p = self.market;
        let n = p.spots.len();
        if rows.start >= rows.end || rows.end > p.dates.len() || assets[0] >= n || assets[1] >= n {
            return Err(EquityPathError::Shape);
        }
        if !log_barriers[0].is_finite() || !log_barriers[1].is_finite() {
            return Err(EquityPathError::Numerical);
        }
        if assets[0] == assets[1] {
            return match (directions[0], directions[1]) {
                (EquityBarrierDirection::Up, EquityBarrierDirection::Up) => self
                    .log_barrier_probabilities(
                        rows,
                        assets[0],
                        EquityBarrierDirection::Up,
                        log_barriers[0].min(log_barriers[1]),
                    ),
                (EquityBarrierDirection::Down, EquityBarrierDirection::Down) => self
                    .log_barrier_probabilities(
                        rows,
                        assets[0],
                        EquityBarrierDirection::Down,
                        log_barriers[0].max(log_barriers[1]),
                    ),
                (EquityBarrierDirection::Down, EquityBarrierDirection::Up) => {
                    if log_barriers[0] >= log_barriers[1] {
                        Ok(BridgeBarrierProbabilities {
                            survival: 0.0,
                            hit: 1.0,
                        })
                    } else {
                        self.double_log_barrier_probabilities(
                            rows,
                            assets[0],
                            log_barriers[0],
                            log_barriers[1],
                        )
                    }
                }
                (EquityBarrierDirection::Up, EquityBarrierDirection::Down) => {
                    if log_barriers[1] >= log_barriers[0] {
                        Ok(BridgeBarrierProbabilities {
                            survival: 0.0,
                            hit: 1.0,
                        })
                    } else {
                        self.double_log_barrier_probabilities(
                            rows,
                            assets[0],
                            log_barriers[1],
                            log_barriers[0],
                        )
                    }
                }
            };
        }

        let (a0, a1) = (assets[0], assets[1]);
        let start_cell = p.cells.partition_point(|c| c.observation < rows.start);
        let end_cell = p.cells.partition_point(|c| c.observation < rows.end);
        let mut x0_curr = Wide::ZERO;
        let mut x1_curr = Wide::ZERO;
        for (k, c) in p.cells[..start_cell].iter().enumerate() {
            x0_curr = x0_curr + self.cell_log_step(k, c, a0);
            x1_curr = x1_curr + self.cell_log_step(k, c, a1);
        }

        let (b0, b1) = (
            Wide::from_f64(log_barriers[0]),
            Wide::from_f64(log_barriers[1]),
        );
        let clr0 = |x: Wide| match directions[0] {
            EquityBarrierDirection::Up => b0 - x,
            EquityBarrierDirection::Down => x - b0,
        };
        let clr1 = |x: Wide| match directions[1] {
            EquityBarrierDirection::Up => b1 - x,
            EquityBarrierDirection::Down => x - b1,
        };

        let mut d0_prev = clr0(x0_curr);
        let mut d1_prev = clr1(x1_curr);
        if d0_prev.hi <= 0. || d1_prev.hi <= 0. {
            return Ok(BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0,
            });
        }

        let sign_corr = if directions[0] == directions[1] {
            1.0
        } else {
            -1.0
        };
        let mut total_log_surv = Wide::ZERO;
        for (offset, c) in p.cells[start_cell..end_cell].iter().enumerate() {
            let x0_next = x0_curr + self.cell_log_step(start_cell + offset, c, a0);
            let x1_next = x1_curr + self.cell_log_step(start_cell + offset, c, a1);
            let d0_next = clr0(x0_next);
            let d1_next = clr1(x1_next);
            if d0_next.hi <= 0. || d1_next.hi <= 0. {
                return Ok(BridgeBarrierProbabilities {
                    survival: 0.0,
                    hit: 1.0,
                });
            }

            let dv0 = c.variance[a0];
            let dv1 = c.variance[a1];
            if dv0 > 0. && dv1 == 0. {
                total_log_surv = total_log_surv
                    + single_cell_log_survival(d0_prev, d0_next, Wide::from_f64(dv0));
            } else if dv0 == 0. && dv1 > 0. {
                total_log_surv = total_log_surv
                    + single_cell_log_survival(d1_prev, d1_next, Wide::from_f64(dv1));
            } else if dv0 > 0. && dv1 > 0. {
                let mut cov_w = Wide::ZERO;
                for (&l0, &l1) in c.loadings[a0].iter().zip(&c.loadings[a1]) {
                    cov_w = cov_w + Wide::from_f64(l0) * l1;
                }
                let denom_w = wide_std_dev(dv0) * wide_std_dev(dv1);
                let raw_rho = (cov_w * sign_corr / denom_w).to_f64();
                if !raw_rho.is_finite() {
                    return Err(EquityPathError::Numerical);
                }
                let rho_eff = raw_rho.clamp(-1.0, 1.0);
                total_log_surv = total_log_surv
                    + wedge_2d_cell_log_survival(
                        d0_prev,
                        d0_next,
                        Wide::from_f64(dv0),
                        d1_prev,
                        d1_next,
                        Wide::from_f64(dv1),
                        rho_eff,
                    );
            }

            x0_curr = x0_next;
            x1_curr = x1_next;
            d0_prev = d0_next;
            d1_prev = d1_next;
        }

        Ok(bridge_probabilities_from_log_survival(total_log_surv))
    }
}

fn bridge_probabilities_from_log_survival(total_log_surv: Wide) -> BridgeBarrierProbabilities {
    if total_log_surv.is_zero() {
        BridgeBarrierProbabilities {
            survival: 1.0,
            hit: 0.0,
        }
    } else if total_log_surv.hi < 0. && total_log_surv.exp2 > 13 {
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0,
        }
    } else {
        let survival = scaled_exp(total_log_surv).to_f64().clamp(0.0, 1.0);
        let hit = (-scaled_exp_m1(total_log_surv)).to_f64().clamp(0.0, 1.0);
        BridgeBarrierProbabilities { survival, hit }
    }
}
