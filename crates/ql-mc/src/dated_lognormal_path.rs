//! Joint lognormal increments for deterministic payout-measure carry and
//! Black variance term structures. Fixing dates need not be model knots.
mod sampling;
use crate::{CorrelationRootKind, MultiAssetMcError, SampleError, dated_path_root};
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{
    DatedEquityIndex, DatedEquityMarketError, EquityDiscountCurve, EquityVarianceCurve,
};
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p};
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
    a.iter().all(|x| {
        matches!(
            x.clock(),
            DayCounter::Act360
                | DayCounter::Act365Fixed
                | DayCounter::Act364
                | DayCounter::Act36525
                | DayCounter::Act366
        )
    }) || a.iter().all(|x| {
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
        let sqrt = |x: f64| {
            if x == 0. {
                Wide::ZERO
            } else {
                let r = Wide::from_f64(x.sqrt());
                (r + Wide::from_f64(x) / r) * 0.5
            }
        };
        let units: Vec<_> = v
            .iter()
            .enumerate()
            .map(|(i, &v)| match self {
                Self::Integrated { .. } if v == quote[i][i] => Wide::from_f64(1.),
                Self::Integrated { .. } => sqrt(v) / sqrt(quote[i][i]),
                Self::Instantaneous { .. } => sqrt(v),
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

    /// Conditional continuous-monitoring survival and hitting probabilities for
    /// `asset` across the observation window `rows` given simulated cell
    /// endpoints. Within each resolved [`EquityGaussianCell`], log-spot drift
    /// is assumed affine in the asset's integrated variance clock so pinned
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
    /// `row_log_barriers[offset]` at each observation row in `rows`, interpolated
    /// linearly in the asset's integrated variance across internal knots.
    pub fn curved_log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        direction: EquityBarrierDirection,
        start_log_barrier: f64,
        row_log_barriers: &[f64],
    ) -> Result<BridgeBarrierProbabilities> {
        let (start_cell, end_cell, mut x_curr) = self.prepare_bridge_window(&rows, asset)?;
        if row_log_barriers.len() != rows.len() {
            return Err(EquityPathError::Shape);
        }
        if !start_log_barrier.is_finite() || !row_log_barriers.iter().all(|b| b.is_finite()) {
            return Err(EquityPathError::Numerical);
        }

        let clearance = |x: Wide, b: Wide| match direction {
            EquityBarrierDirection::Up => b - x,
            EquityBarrierDirection::Down => x - b,
        };
        let mut b_curr = Wide::from_f64(start_log_barrier);
        let mut d_prev = clearance(x_curr, b_curr);
        if d_prev.hi <= 0. {
            return Ok(BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0,
            });
        }

        let cells = &self.market.cells;
        let mut total_log_surv = Wide::ZERO;
        let mut cell_idx = start_cell;
        for (r_idx, &b_end_f) in row_log_barriers.iter().enumerate() {
            let obs_row = rows.start + r_idx;
            let row_end =
                cell_idx + cells[cell_idx..end_cell].partition_point(|c| c.observation == obs_row);
            let b_row_start = b_curr;
            let b_row_end = Wide::from_f64(b_end_f);
            let b_span = b_row_end - b_row_start;
            let count = row_end - cell_idx;
            let mut v_tot = Wide::ZERO;
            if count > 1 {
                for c in &cells[cell_idx..row_end] {
                    v_tot = v_tot + Wide::from_f64(c.variance[asset]);
                }
            }
            let mut v_acc = Wide::ZERO;
            for (sub, c) in cells[cell_idx..row_end].iter().enumerate() {
                let x_next = x_curr + self.cell_log_step(cell_idx + sub, c, asset);
                let dv_f = c.variance[asset];
                let b_next = if sub + 1 == count {
                    b_row_end
                } else if !v_tot.is_zero() {
                    v_acc = v_acc + Wide::from_f64(dv_f);
                    b_row_start + b_span * (v_acc / v_tot)
                } else {
                    b_row_start + b_span * ((sub + 1) as f64 / count as f64)
                };
                let d_next = clearance(x_next, b_next);
                if d_next.hi <= 0. {
                    return Ok(BridgeBarrierProbabilities {
                        survival: 0.0,
                        hit: 1.0,
                    });
                }
                if dv_f > 0. {
                    total_log_surv = total_log_surv
                        + single_cell_log_survival(d_prev, d_next, Wide::from_f64(dv_f));
                }
                x_curr = x_next;
                b_curr = b_next;
                d_prev = d_next;
            }
            cell_idx = row_end;
        }

        Ok(bridge_probabilities_from_log_survival(total_log_surv))
    }

    /// Conditional continuous-monitoring survival and hitting probabilities inside a
    /// parallel piecewise-linear (exponentially curved, Kunitomo & Ikeda 1992)
    /// log-spot corridor `(lower(t), lower(t) + corridor_log_width)` across `rows`.
    pub fn curved_double_log_barrier_probabilities(
        self,
        rows: std::ops::Range<usize>,
        asset: usize,
        start_lower_log_barrier: f64,
        row_lower_log_barriers: &[f64],
        corridor_log_width: f64,
    ) -> Result<BridgeBarrierProbabilities> {
        let (start_cell, end_cell, mut x_curr) = self.prepare_bridge_window(&rows, asset)?;
        if row_lower_log_barriers.len() != rows.len() {
            return Err(EquityPathError::Shape);
        }
        if !start_lower_log_barrier.is_finite()
            || !row_lower_log_barriers.iter().all(|b| b.is_finite())
            || !corridor_log_width.is_finite()
            || corridor_log_width <= 0.
        {
            return Err(EquityPathError::Numerical);
        }
        let h_width = Wide::from_f64(corridor_log_width);
        let mut b_low_curr = Wide::from_f64(start_lower_log_barrier);
        let mut d_low_prev = x_curr - b_low_curr;
        let mut d_up_prev = h_width - d_low_prev;
        if d_low_prev.hi <= 0. || d_up_prev.hi <= 0. {
            return Ok(BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0,
            });
        }

        let cells = &self.market.cells;
        let mut total_log_surv = Wide::ZERO;
        let mut cell_idx = start_cell;
        for (r_idx, &b_end_f) in row_lower_log_barriers.iter().enumerate() {
            let obs_row = rows.start + r_idx;
            let row_end =
                cell_idx + cells[cell_idx..end_cell].partition_point(|c| c.observation == obs_row);
            let b_row_start = b_low_curr;
            let b_row_end = Wide::from_f64(b_end_f);
            let b_span = b_row_end - b_row_start;
            let count = row_end - cell_idx;
            let mut v_tot = Wide::ZERO;
            if count > 1 {
                for c in &cells[cell_idx..row_end] {
                    v_tot = v_tot + Wide::from_f64(c.variance[asset]);
                }
            }
            let mut v_acc = Wide::ZERO;
            for (sub, c) in cells[cell_idx..row_end].iter().enumerate() {
                let dx = self.cell_log_step(cell_idx + sub, c, asset);
                let x_next = x_curr + dx;
                let dv_f = c.variance[asset];
                let b_low_next = if sub + 1 == count {
                    b_row_end
                } else if !v_tot.is_zero() {
                    v_acc = v_acc + Wide::from_f64(dv_f);
                    b_row_start + b_span * (v_acc / v_tot)
                } else {
                    b_row_start + b_span * ((sub + 1) as f64 / count as f64)
                };
                let d_low_next = x_next - b_low_next;
                let d_up_next = h_width - d_low_next;
                if d_low_next.hi <= 0. || d_up_next.hi <= 0. {
                    return Ok(BridgeBarrierProbabilities {
                        survival: 0.0,
                        hit: 1.0,
                    });
                }
                if dv_f > 0. {
                    let dy = d_low_next - d_low_prev;
                    total_log_surv = total_log_surv
                        + corridor_cell_log_survival(
                            d_low_prev,
                            d_up_prev,
                            d_low_next,
                            d_up_next,
                            h_width,
                            dy,
                            Wide::from_f64(dv_f),
                        );
                }
                x_curr = x_next;
                b_low_curr = b_low_next;
                d_low_prev = d_low_next;
                d_up_prev = d_up_next;
            }
            cell_idx = row_end;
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
                let cov: f64 = c.loadings[a0]
                    .iter()
                    .zip(&c.loadings[a1])
                    .map(|(&l0, &l1)| l0 * l1)
                    .sum();
                let rho_eff = (sign_corr * cov / (dv0 * dv1).sqrt()).clamp(-1.0, 1.0);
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

fn single_cell_log_survival(d_prev: Wide, d_next: Wide, dv: Wide) -> Wide {
    let exponent = -(d_prev * d_next * 2.) / dv;
    if exponent.hi < 0. && exponent.exp2 > 13 {
        Wide::ZERO
    } else if exponent.to_f64() >= -0.5 {
        scaled_ln(-scaled_exp_m1(exponent))
    } else {
        scaled_ln_1p(-scaled_exp(exponent))
    }
}

#[inline]
fn wide_sqrt_mc(v: Wide) -> Wide {
    if v.is_zero() {
        return Wide::ZERO;
    }
    let e = v.exp2.div_euclid(2);
    let root = Wide::from_f64(v.scale_exp2(-2 * e).to_f64().sqrt()).scale_exp2(e);
    (root + v / root) * 0.5
}

const GL16_X: [f64; 16] = [
    -9.894_009_349_916_499e-1,
    -9.445_750_230_732_326e-1,
    -8.656_312_023_878_318e-1,
    -7.554_044_083_550_03e-1,
    -6.178_762_444_026_438e-1,
    -4.580_167_776_572_273_7e-1,
    -2.816_035_507_792_589e-1,
    -9.501_250_983_763_744e-2,
    9.501_250_983_763_744e-2,
    2.816_035_507_792_589e-1,
    4.580_167_776_572_273_7e-1,
    6.178_762_444_026_438e-1,
    7.554_044_083_550_03e-1,
    8.656_312_023_878_318e-1,
    9.445_750_230_732_326e-1,
    9.894_009_349_916_499e-1,
];

const GL16_W: [f64; 16] = [
    2.715_245_941_175_417_6e-2,
    6.225_352_393_864_745_6e-2,
    9.515_851_168_249_26e-2,
    1.246_289_712_555_340_7e-1,
    1.495_959_888_165_767e-1,
    1.691_565_193_950_026_5e-1,
    1.826_034_150_449_236_4e-1,
    1.894_506_104_550_686_4e-1,
    1.894_506_104_550_686_4e-1,
    1.826_034_150_449_236_4e-1,
    1.691_565_193_950_026_5e-1,
    1.495_959_888_165_767e-1,
    1.246_289_712_555_340_7e-1,
    9.515_851_168_249_26e-2,
    6.225_352_393_864_745_6e-2,
    2.715_245_941_175_417_6e-2,
];

#[inline]
fn wrap_pi_f64(x: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let mut r = x % two_pi;
    if r >= std::f64::consts::PI {
        r -= two_pi;
    } else if r < -std::f64::consts::PI {
        r += two_pi;
    }
    r
}

fn wedge_2d_cell_log_survival(
    d0_prev: Wide,
    d0_next: Wide,
    dv0: Wide,
    d1_prev: Wide,
    d1_next: Wide,
    dv1: Wide,
    rho_eff: f64,
) -> Wide {
    let sd0 = wide_sqrt_mc(dv0);
    let sd1 = wide_sqrt_mc(dv1);
    let h0_a = d0_prev / sd0;
    let h0_b = d0_next / sd0;
    let h1_a = d1_prev / sd1;
    let h1_b = d1_next / sd1;

    if rho_eff == 0.0 {
        return single_cell_log_survival(d0_prev, d0_next, dv0)
            + single_cell_log_survival(d1_prev, d1_next, dv1);
    }
    if rho_eff >= 1.0 - 1e-12 {
        let min_a = if (h0_a - h1_a).hi <= 0. { h0_a } else { h1_a };
        let min_b = if (h0_b - h1_b).hi <= 0. { h0_b } else { h1_b };
        return single_cell_log_survival(min_a, min_b, Wide::from_f64(1.0));
    }
    if rho_eff <= -1.0 + 1e-12 {
        let h_width = (h0_a + h1_a + h0_b + h1_b) * 0.5;
        let dx = h0_b - h0_a;
        return corridor_cell_log_survival(
            h0_a,
            h_width - h0_a,
            h0_b,
            h_width - h0_b,
            h_width,
            dx,
            Wide::from_f64(1.0),
        );
    }

    let sin_beta = (1.0 - rho_eff * rho_eff).sqrt();
    let beta = (-rho_eff).acos();
    let h0_af = h0_a.to_f64();
    let h0_bf = h0_b.to_f64();
    let h1_af = h1_a.to_f64();
    let h1_bf = h1_b.to_f64();

    // Scale out common power-of-two factor when clearances are subnormal/tiny so hypot/atan2 never underflow.
    let min_exp = h0_a.exp2.min(h1_a.exp2).min(h0_b.exp2).min(h1_b.exp2);
    let (r0, th0, r1, th1, z_wide) = if min_exp < -400 {
        let s_a = -(h0_a.exp2.max(h1_a.exp2));
        let s_b = -(h0_b.exp2.max(h1_b.exp2));
        let a0s = h0_a.scale_exp2(s_a).to_f64();
        let a1s = h1_a.scale_exp2(s_a).to_f64();
        let b0s = h0_b.scale_exp2(s_b).to_f64();
        let b1s = h1_b.scale_exp2(s_b).to_f64();
        let ux0 = (a0s - rho_eff * a1s) / sin_beta;
        let ux1 = (b0s - rho_eff * b1s) / sin_beta;
        let r0s = ux0.hypot(a1s);
        let r1s = ux1.hypot(b1s);
        let t0 = a1s.atan2(ux0).clamp(0.0, beta);
        let t1 = b1s.atan2(ux1).clamp(0.0, beta);
        let zw = (Wide::from_f64(r0s) * Wide::from_f64(r1s)).scale_exp2(-(s_a + s_b));
        (
            Wide::from_f64(r0s).scale_exp2(-s_a).to_f64(),
            t0,
            Wide::from_f64(r1s).scale_exp2(-s_b).to_f64(),
            t1,
            zw,
        )
    } else {
        let ux0 = (h0_af - rho_eff * h1_af) / sin_beta;
        let ux1 = (h0_bf - rho_eff * h1_bf) / sin_beta;
        let r0f = ux0.hypot(h1_af);
        let r1f = ux1.hypot(h1_bf);
        let t0 = h1_af.atan2(ux0).clamp(0.0, beta);
        let t1 = h1_bf.atan2(ux1).clamp(0.0, beta);
        (r0f, t0, r1f, t1, Wide::from_f64(r0f) * Wide::from_f64(r1f))
    };
    let _ = (r0, r1);
    let z = z_wide.to_f64();

    if z <= 1.5 {
        // Fourier-Bessel log-survival expansion anchored at mode n = 1 so tiny z never underflows.
        if z_wide.is_zero() {
            return Wide::from_f64(-1.0e100);
        }
        let dth = (th0 - th1).abs();
        let pi = std::f64::consts::PI;
        let nu1 = pi / beta;
        let half_z_w = z_wide * 0.5;
        let log_half_z_w = scaled_ln(half_z_w);
        let log_lead_1 =
            log_half_z_w * nu1 - Wide::from_f64(ql_math::lgamma_f64(nu1 + 1.0) + z * dth.cos());

        let z2_4 = 0.25 * z * z;
        let bessel_series = |nu: f64| -> f64 {
            if z2_4 == 0.0 {
                return 1.0;
            }
            let mut term = 1.0;
            let mut sum = 1.0;
            for m in 1_u32..=64 {
                let mf = f64::from(m);
                term *= z2_4 / (mf * (nu + mf));
                sum += term;
                if term <= sum * 1e-17 {
                    break;
                }
            }
            sum
        };

        let mut rel_sum = bessel_series(nu1) * (nu1 * th0).sin() * (nu1 * th1).sin();
        let log_half_z_f = log_half_z_w.to_f64();
        let lgamma1 = ql_math::lgamma_f64(nu1 + 1.0);
        for n in 2_u32..=64 {
            let nf = f64::from(n);
            let nu = nf * pi / beta;
            let d_log = (nu - nu1) * log_half_z_f - (ql_math::lgamma_f64(nu + 1.0) - lgamma1);
            if d_log < -80.0 {
                break;
            }
            let radial = d_log.exp() * bessel_series(nu);
            let contrib = radial * (nu * th0).sin() * (nu * th1).sin();
            rel_sum += contrib;
            if n >= 6 && nf * nf * radial <= rel_sum.abs() * 1e-17 {
                break;
            }
        }
        if rel_sum <= 0.0 {
            return Wide::from_f64(-1.0e100);
        }
        Wide::from_f64((4.0 * pi / beta).ln()) + log_lead_1 + Wide::from_f64(rel_sum.ln())
    } else {
        // Carslaw-Sommerfeld reflection + Cauchy/geometric-Gaussian diffraction dual (computes P_hit directly).
        let pi = std::f64::consts::PI;
        let dth = (th0 - th1).abs();
        let sth = th0 + th1;
        let q = pi / beta;
        let s_max = 2.0 * (45.0 / z).sqrt().asinh();
        let sig = 1.0 / z.sqrt();

        let g_minus_free = |psi: f64, skip_m0: bool| -> f64 {
            let m_max = ((pi + psi.abs()) / (2.0 * beta)).ceil() as i32 + 1;
            let mut acc = 0.0;
            for m in -m_max..=m_max {
                if skip_m0 && m == 0 {
                    continue;
                }
                let ang = psi + 2.0 * f64::from(m) * beta;
                let aa = ang.abs();
                if (aa - pi).abs() <= 1e-15 {
                    let c = (0.5 * dth).cos();
                    let ex = -2.0 * z * c * c;
                    if ex > -750.0 {
                        acc += 0.5 * ex.exp();
                    }
                } else if aa < pi {
                    let ex = -2.0 * z * (0.5 * (aa + dth)).sin() * (0.5 * (aa - dth)).sin();
                    if ex > -750.0 {
                        acc += ex.exp();
                    }
                }
            }

            let cos_half_dth = (0.5 * dth).cos();
            let base_exp = -2.0 * z * cos_half_dth * cos_half_dth;
            if base_exp > -750.0 {
                let pref = base_exp.exp();
                for b_raw in [q * (pi + psi), q * (pi - psi)] {
                    let delta = wrap_pi_f64(b_raw);
                    let a = (0.5 * delta).sin().abs();
                    if a <= 1e-15 {
                        continue;
                    }
                    let s_c = s_max.min((2.0 / q) * a.asinh());
                    let u_hi = (0.5 * q * s_c).sinh().atan2(a);
                    let u_half = 0.5 * u_hi;
                    let mut core_int = 0.0;
                    for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
                        let u = u_half * (xi + 1.0);
                        let sh1 = a * u.tan();
                        let ch1 = (1.0 + sh1 * sh1).sqrt();
                        let s1 = (2.0 / q) * sh1.asinh();
                        let sh_s1 = (0.5 * s1).sinh();
                        let ex = -2.0 * z * sh_s1 * sh_s1;
                        if ex > -750.0 {
                            core_int += u_half * wi * ex.exp() / ch1;
                        }
                    }
                    let mut val = ((0.5 * delta).cos() / q) * core_int;

                    if s_c < s_max {
                        let mut knots = [0.0; 48];
                        let mut nk = 1_usize;
                        knots[0] = s_c;
                        let mut cur = s_c;
                        let lim = sig.min(s_max);
                        while cur * 4.0 < lim && nk + 6 < knots.len() {
                            cur *= 4.0;
                            knots[nk] = cur;
                            nk += 1;
                        }
                        for kp in [0.5 * sig, sig, 2.5 * sig, s_max] {
                            if kp > knots[nk - 1] && kp <= s_max {
                                knots[nk] = kp;
                                nk += 1;
                            }
                        }
                        if knots[nk - 1] < s_max {
                            knots[nk] = s_max;
                            nk += 1;
                        }
                        let mut tail_v = 0.0;
                        'panels: for p_idx in 0..(nk - 1) {
                            let s_lo = knots[p_idx];
                            let s_hi = knots[p_idx + 1];
                            let half = 0.5 * (s_hi - s_lo);
                            let mid = 0.5 * (s_hi + s_lo);
                            let mut any_valid = false;
                            for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
                                let sn = mid + half * xi;
                                let qsn = 0.5 * q * sn;
                                if qsn >= 350.0 {
                                    continue;
                                }
                                any_valid = true;
                                let sh_s = (0.5 * sn).sinh();
                                let ex = -2.0 * z * sh_s * sh_s;
                                if ex > -750.0 {
                                    let sh_q = qsn.sinh();
                                    tail_v += half * wi * ex.exp() / (sh_q * sh_q + a * a);
                                }
                            }
                            if !any_valid {
                                break 'panels;
                            }
                        }
                        val += 0.25 * delta.sin().abs() * tail_v;
                    }
                    acc -= (q / pi).copysign(delta) * pref * val;
                }
            }
            acc
        };

        let p_hit = (g_minus_free(sth, false) - g_minus_free(dth, true)).clamp(0.0, 1.0);
        if p_hit <= 0.5 {
            scaled_ln_1p(-Wide::from_f64(p_hit))
        } else if p_hit >= 1.0 {
            Wide::from_f64(-1.0e100)
        } else {
            scaled_ln(Wide::from_f64(1.0 - p_hit))
        }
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

#[inline]
fn wide_pi() -> Wide {
    Wide::from_dd_exp2(std::f64::consts::PI, 1.224_646_799_147_353_2e-16, 0)
}

#[inline]
fn wide_exp_neg(pos_arg: Wide) -> Wide {
    if pos_arg.hi > 0. && pos_arg.exp2 > 13 {
        Wide::ZERO
    } else {
        scaled_exp(-pos_arg)
    }
}

#[inline]
fn wide_neg_expm1_neg(pos_arg: Wide) -> Wide {
    if pos_arg.hi > 0. && pos_arg.exp2 > 13 {
        Wide::from_f64(1.0)
    } else {
        -scaled_exp_m1(-pos_arg)
    }
}

/// Evaluates `sin(n_mode * pi * d_low / h)` in 106-bit `Wide` anchored at the
/// nearer barrier (`min(d_low, d_up) <= h / 2`) so tiny clearances never cancel.
fn wide_sin_pi_clearance(d_low: Wide, d_up: Wide, h: Wide, n_mode: u32) -> Wide {
    let (m_clear, near_upper) = if (d_low - d_up).hi <= 0. {
        (d_low, false)
    } else {
        (d_up, true)
    };
    let u = (m_clear * f64::from(n_mode)) / h;
    let q = (u * 2.0).to_f64().round() as i32;
    let t = u - Wide::from_f64(0.5 * f64::from(q));
    let x = wide_pi() * t;
    let x2 = x * x;

    let raw = match q & 3 {
        0 | 2 => {
            let mut sum = x;
            let mut term = x;
            for j in 1_u32..=14 {
                let denom = f64::from(2 * j) * f64::from(2 * j + 1);
                term = -(term * x2) / denom;
                sum = sum + term;
                if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
                    break;
                }
            }
            if (q & 3) == 2 { -sum } else { sum }
        }
        _ => {
            let mut sum = Wide::from_f64(1.0);
            let mut term = Wide::from_f64(1.0);
            for j in 1_u32..=14 {
                let denom = f64::from(2 * j - 1) * f64::from(2 * j);
                term = -(term * x2) / denom;
                sum = sum + term;
                if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
                    break;
                }
            }
            if (q & 3) == 3 { -sum } else { sum }
        }
    };
    if near_upper && n_mode.is_multiple_of(2) {
        -raw
    } else {
        raw
    }
}

/// Single-cell log survival probability for a pinned Brownian bridge in `(0, h)`
/// with endpoint clearances `(d0, u0)` and `(d1, u1)` (`d + u = h`) and variance `dv > 0`.
fn corridor_cell_log_survival(
    d0: Wide,
    u0: Wide,
    d1: Wide,
    u1: Wide,
    h: Wide,
    dx: Wide,
    dv: Wide,
) -> Wide {
    let pi = wide_pi();
    let ratio = (h * h) / dv;
    if (ratio - pi).hi >= 0. {
        let one = Wide::from_f64(1.0);
        let gamma_low_1 = (d0 * d1 * 2.0) / dv;
        let gamma_up_1 = (u0 * u1 * 2.0) / dv;
        if (gamma_low_1 - one).hi >= 0. && (gamma_up_1 - one).hi >= 0. {
            // Interior rare-hit regime: accumulate P_hit directly to preserve subnormal tails.
            let mut p_hit = Wide::ZERO;
            let min_g1 = if (gamma_low_1 - gamma_up_1).hi <= 0. {
                gamma_low_1
            } else {
                gamma_up_1
            };
            for k in 1_u32..=12 {
                let km1_h = h * f64::from(k - 1);
                let kh = h * f64::from(k);
                let g_low = ((km1_h + d0) * (km1_h + d1) * 2.0) / dv;
                let g_up = ((km1_h + u0) * (km1_h + u1) * 2.0) / dv;
                if k >= 2 && (g_low - min_g1).to_f64() > 120.0 && (g_up - min_g1).to_f64() > 120.0 {
                    break;
                }
                let d_pos = (kh * (km1_h + u0 + d1) * 2.0) / dv;
                let d_neg = (kh * (km1_h + d0 + u1) * 2.0) / dv;
                let term = (wide_exp_neg(g_low) + wide_exp_neg(g_up))
                    - (wide_exp_neg(d_pos) + wide_exp_neg(d_neg));
                p_hit = p_hit + term;
            }
            return scaled_ln_1p(-p_hit);
        }

        // Near-barrier regime: evaluate P_surv directly via cancellation-free paired reflections.
        let x0_low = (d0 - u0).hi <= 0.;
        let x1_low = (d1 - u1).hi <= 0.;
        let mut p_surv;
        if x0_low == x1_low {
            // Same-side corner: pair m = +k and m = -k using hyperbolic expm1 factoring.
            let (e0, o0, e1) = if x0_low { (d0, u0, d1) } else { (u0, d0, u1) };
            let q0 = wide_neg_expm1_neg((e0 * e1 * 2.0) / dv);
            p_surv = q0;
            let rem0 = {
                let r = o0 - e1;
                if r.hi < 0. { Wide::ZERO } else { r }
            };
            let sum_e = e0 + e1;
            for k in 1_u32..=12 {
                let kh = h * f64::from(k);
                let km1_h = h * f64::from(k - 1);
                let m_k = (kh * (km1_h + rem0) * 2.0) / dv;
                if k >= 2 && m_k.hi > 0. && m_k.exp2 > 7 {
                    break;
                }
                let exp_m = wide_exp_neg(m_k);
                let exp_p = wide_exp_neg((kh * (kh + sum_e) * 2.0) / dv);
                let f0 = wide_neg_expm1_neg((kh * e0 * 4.0) / dv);
                let f1 = wide_neg_expm1_neg((kh * e1 * 4.0) / dv);
                let term = q0 * (exp_m + exp_p) - exp_m * f0 * f1;
                p_surv = p_surv + term;
            }
        } else {
            // Opposite-side corner: pair half-integer reflections (m = k - 1) + (m = -k).
            let (e0, o0, e1, o1) = if x0_low {
                (d0, u0, u1, d1)
            } else {
                (u0, d0, d1, u1)
            };
            let q_cross = wide_neg_expm1_neg((e0 * e1 * 2.0) / dv);
            let rem0 = {
                let r = o0 - e1;
                if r.hi < 0. { Wide::ZERO } else { r }
            };
            p_surv = Wide::ZERO;
            for k in 1_u32..=12 {
                let km1_h = h * f64::from(k - 1);
                let c_k = h * f64::from(2 * k - 1);
                let a_km1 = (km1_h * (km1_h + rem0) * 2.0) / dv;
                if k >= 2 && a_km1.hi > 0. && a_km1.exp2 > 7 {
                    break;
                }
                let exp_a = wide_exp_neg(a_km1);
                let b_km1 = ((km1_h + e0) * (km1_h + o1) * 2.0) / dv;
                let b_mk = ((km1_h + o0) * (km1_h + e1) * 2.0) / dv;
                let f0 = wide_neg_expm1_neg((c_k * e0 * 2.0) / dv);
                let f1 = wide_neg_expm1_neg((c_k * e1 * 2.0) / dv);
                let term = exp_a * f0 * f1 - (wide_exp_neg(b_km1) + wide_exp_neg(b_mk)) * q_cross;
                p_surv = p_surv + term;
            }
        }
        scaled_ln(p_surv)
    } else {
        // Narrow corridor (H^2 / dv < pi): Fourier sin-eigenfunction dual.
        let alpha = (pi * pi) / (ratio * 2.0);
        let mut series = wide_sin_pi_clearance(d0, u0, h, 1) * wide_sin_pi_clearance(d1, u1, h, 1);
        for n in 2_u32..=12 {
            let decay_arg = alpha * f64::from(n * n - 1);
            if decay_arg.hi > 0. && decay_arg.exp2 > 7 {
                break;
            }
            let s0 = wide_sin_pi_clearance(d0, u0, h, n);
            let s1 = wide_sin_pi_clearance(d1, u1, h, n);
            series = series + wide_exp_neg(decay_arg) * s0 * s1;
        }
        scaled_ln((pi * 8.0) / ratio) * 0.5 + (dx * dx) / (dv * 2.0) - alpha + scaled_ln(series)
    }
}
