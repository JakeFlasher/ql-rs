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
                let mut cov_w = Wide::ZERO;
                for (&l0, &l1) in c.loadings[a0].iter().zip(&c.loadings[a1]) {
                    cov_w = cov_w + Wide::from_f64(l0) * l1;
                }
                let denom_w = wide_sqrt_mc(Wide::from_f64(dv0)) * wide_sqrt_mc(Wide::from_f64(dv1));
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
fn wide_abs(x: Wide) -> Wide {
    if x.hi < 0.0 { -x } else { x }
}

#[inline]
fn wide_neg_expm1(x: Wide) -> Wide {
    if x.hi < 0.0 && x.exp2 > 13 {
        Wide::from_f64(1.0)
    } else {
        -scaled_exp_m1(x)
    }
}

/// Evaluates `atan(x)` for `x >= 0` in 106-bit `Wide`, preserving subnormal `x`.
fn wide_atan_pos(x: Wide) -> Wide {
    if x.is_zero() || x.hi <= 0.0 {
        return Wide::ZERO;
    }
    if x.exp2 < -60 {
        return x;
    }
    let one = Wide::from_f64(1.0);
    if (x - one).hi > 0.0 {
        return wide_pi() * 0.5 - wide_atan_pos(one / x);
    }
    let y1 = x / (one + wide_sqrt_mc(one + x * x));
    let y = y1 / (one + wide_sqrt_mc(one + y1 * y1));
    let y2 = y * y;
    let mut sum = y;
    let mut pw = y;
    for k in 1_u32..=28 {
        pw = -(pw * y2);
        let term = pw / f64::from(2 * k + 1);
        sum = sum + term;
        if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
            break;
        }
    }
    sum * 4.0
}

/// Evaluates `(sin(x), cos(x))` in 106-bit `Wide`, preserving tiny `|x|`.
fn wide_sin_cos(x: Wide) -> (Wide, Wide) {
    let one = Wide::from_f64(1.0);
    if x.is_zero() || x.exp2 < -60 {
        return (x, one);
    }
    let half_pi = wide_pi() * 0.5;
    let q = (x / half_pi).to_f64().round() as i64;
    let r = x - half_pi * (q as f64);
    let r2 = r * r;

    let mut s = r;
    let mut ts = r;
    for k in 1_u32..=16 {
        ts = -(ts * r2) / (f64::from(2 * k) * f64::from(2 * k + 1));
        s = s + ts;
        if ts.is_zero() || ts.exp2 < s.exp2.saturating_sub(115) {
            break;
        }
    }
    let mut c = one;
    let mut tc = one;
    for k in 1_u32..=16 {
        tc = -(tc * r2) / (f64::from(2 * k - 1) * f64::from(2 * k));
        c = c + tc;
        if tc.is_zero() || tc.exp2 < c.exp2.saturating_sub(115) {
            break;
        }
    }
    match q.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[inline]
fn wide_wrap_pi(x: Wide) -> Wide {
    let pi = wide_pi();
    let tau = pi * 2.0;
    let k = (x / tau).to_f64().round();
    let mut r = x - tau * k;
    if (r - pi).hi >= 0.0 {
        r = r - tau;
    } else if (r + pi).hi < 0.0 {
        r = r + tau;
    }
    r
}

/// Exact Olver uniform asymptotic polynomials `U_k(p) / p^k = sum_j c_j p^{2j}` (DLMF 10.41.10).
const OLVER_U_COEFFS: [&[f64]; 8] = [
    &[0.125, -0.208_333_333_333_333_34],
    &[
        0.070_312_5,
        -0.401_041_666_666_666_7,
        0.334_201_388_888_888_9,
    ],
    &[
        0.073_242_187_5,
        -0.891_210_937_5,
        1.846_462_673_611_111_2,
        -1.025_812_596_450_617_3,
    ],
    &[
        0.112_152_099_609_375,
        -2.364_086_914_062_5,
        8.789_123_535_156_25,
        -11.207_002_616_222_994,
        4.669_584_423_426_247,
    ],
    &[
        0.227_108_001_708_984_38,
        -7.368_794_359_479_632,
        42.534_998_745_388_46,
        -91.818_241_543_240_02,
        84.636_217_674_600_73,
        -28.212_072_558_200_244,
    ],
    &[
        0.572_501_420_974_731_4,
        -26.491_430_486_951_554,
        218.190_511_744_211_6,
        -699.579_627_376_132_5,
        1_059.990_452_527_999_9,
        -765.252_468_141_181_7,
        212.570_130_039_217_13,
    ],
    &[
        1.727_727_502_584_457_4,
        -108.090_919_788_394_66,
        1_200.902_913_216_352_5,
        -5_305.646_978_613_403,
        11_655.393_336_864_534,
        -13_586.550_006_434_138,
        8_061.722_181_737_309,
        -1_919.457_662_318_407,
    ],
    &[
        6.074_042_001_273_483,
        -493.915_304_773_088,
        7_109.514_302_489_364,
        -41_192.654_968_897_55,
        122_200.464_983_017_46,
        -203_400.177_280_415_55,
        192_547.001_232_531_53,
        -96_980.598_388_637_52,
        20_204.291_330_966_15,
    ],
];

#[inline]
fn olver_bessel_series(nu: f64, z: f64) -> f64 {
    let r = nu.hypot(z);
    let p = nu / r;
    let p2 = p * p;
    let inv_r = 1.0 / r;
    let mut pw = inv_r;
    let mut sum = 1.0;
    for coeffs in OLVER_U_COEFFS {
        let mut val = 0.0;
        for &c in coeffs.iter().rev() {
            val = val * p2 + c;
        }
        sum += val * pw;
        pw *= inv_r;
    }
    sum
}

/// Evaluates `z * (sqrt(1 + t^2) - 1 - t * asinh(t))` with `t = nu / z` in 106-bit `Wide`.
fn wide_olvers_g(nu: Wide, z: Wide) -> Wide {
    let one = Wide::from_f64(1.0);
    let t = nu / z;
    if (t - Wide::from_f64(0.25)).hi <= 0.0 {
        let t2 = t * t;
        let mut sum = Wide::ZERO;
        let mut coeff = one;
        let mut pw = t2;
        for k in 0_u32..40 {
            let kf = f64::from(k);
            let term = (coeff * pw) / ((2.0 * kf + 1.0) * (2.0 * kf + 2.0));
            sum = if k.is_multiple_of(2) {
                sum - term
            } else {
                sum + term
            };
            if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
                break;
            }
            coeff = coeff * (2.0 * kf + 1.0) / (2.0 * kf + 2.0);
            pw = pw * t2;
        }
        z * sum
    } else {
        let r = wide_sqrt_mc(nu * nu + z * z);
        let asinh_t = scaled_ln(t + wide_sqrt_mc(one + t * t));
        (nu * nu) / (r + z) - nu * asinh_t
    }
}

fn push_boundary_layer_knots(cands: &mut [f64], len: &mut usize, lam: f64, center: f64, hi: f64) {
    if !lam.is_finite() || lam <= 0.0 {
        return;
    }
    let mut push = |v: f64| {
        if *len < cands.len() && v.is_finite() && v > 0.0 && v < hi {
            cands[*len] = v;
            *len += 1;
        }
    };
    if center > 0.0 {
        push((1.0 / lam).min(0.5 * center));
    }
    for mult in [0.5, 2.0, 6.0, 18.0, 40.0] {
        push(mult / lam);
    }
}

fn build_sorted_knots(cands: &mut [f64], len: usize, out: &mut [f64]) -> usize {
    cands[..len].sort_by(f64::total_cmp);
    out[0] = 0.0;
    let mut nk = 1_usize;
    for &c in &cands[..len] {
        if nk < out.len() && c.is_finite() && c > out[nk - 1] {
            out[nk] = c;
            nk += 1;
        }
    }
    nk
}

/// Exact log-survival for a pinned standard Brownian bridge above the two-segment
/// concave lower boundary `-min((1-t)*h0_a + t*h0_b, (1-t)*h1_a + t*h1_b)` when the
/// two clearance lines cross at interior `t* in (0, 1)` (Wang & Pötzelberger 1997).
fn crossing_collinear_log_survival(h0_a: Wide, h1_a: Wide, h0_b: Wide, h1_b: Wide) -> Wide {
    let one = Wide::from_f64(1.0);
    let da = h0_a - h1_a;
    let db = h0_b - h1_b;
    let abs_da = wide_abs(da);
    let abs_db = wide_abs(db);
    let denom = abs_da + abs_db;
    let ts = abs_da / denom;
    let one_m_ts = abs_db / denom;
    let hs = one_m_ts * h0_a + ts * h0_b;
    let sig_s = wide_sqrt_mc(ts * one_m_ts);
    let ma = if da.hi <= 0. { h0_a } else { h1_a };
    let mb = if db.hi <= 0. { h0_b } else { h1_b };
    let al_sig = (ma * 2.0) * sig_s / ts;
    let be_sig = (mb * 2.0) * sig_s / one_m_ts;
    let z0_w = hs / sig_s;
    let z0 = z0_w.to_f64();
    let al_sig_f = al_sig.to_f64();
    let be_sig_f = be_sig.to_f64();

    let tau = wide_pi() * 2.0;
    let inv_sqrt_2pi = one / wide_sqrt_mc(tau);

    // Positive quadrature of P_surv = (1/sqrt(2*pi)) \int_0^\infty exp(-(w-z0)^2/2)
    // * (-expm1(-al_sig*w)) * (-expm1(-be_sig*w)) dw around Gaussian peak z0 > 0.
    let mut cands = [0.0_f64; 20];
    let mut nc = 0_usize;
    let hi_z0 = z0 + 9.0;
    for v in [
        (z0 - 9.0).max(0.0),
        (z0 - 3.0).max(0.0),
        z0,
        z0 + 3.0,
        hi_z0,
    ] {
        if v > 0.0 && v.is_finite() {
            cands[nc] = v;
            nc += 1;
        }
    }
    push_boundary_layer_knots(&mut cands, &mut nc, al_sig_f, z0, hi_z0);
    push_boundary_layer_knots(&mut cands, &mut nc, be_sig_f, z0, hi_z0);
    let mut knots = [0.0_f64; 21];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);

    let mut p_surv = Wide::ZERO;
    for p_idx in 0..(nk - 1) {
        let lo = knots[p_idx];
        let hi = knots[p_idx + 1];
        let half = 0.5 * (hi - lo);
        let mid = 0.5 * (hi + lo);
        for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
            let wf = mid + half * xi;
            let ww = Wide::from_f64(wf);
            let dz = ww - z0_w;
            let g = scaled_exp(-dz * dz * 0.5);
            let f1 = -scaled_exp_m1(-al_sig * ww);
            let f2 = -scaled_exp_m1(-be_sig * ww);
            p_surv = p_surv + g * f1 * f2 * (half * wi);
        }
    }
    p_surv = p_surv * inv_sqrt_2pi;

    if (p_surv - Wide::from_f64(0.5)).hi <= 0. {
        if p_surv.is_zero() || p_surv.hi <= 0. {
            return Wide::from_f64(-1.0e100);
        }
        return scaled_ln(p_surv);
    }

    // Cancellation-free rare-hit dual: P_hit = Phi(-z0) + I(alpha) + (I(beta) - I(alpha + beta)),
    // where I(lam) = exp(-lam*hs + 0.5*(lam*sig_s)^2) * Phi(z0 - lam*sig_s).
    let exp_neg_half_z02 = scaled_exp(-z0_w * z0_w * 0.5);
    let phi_neg_z0 =
        inv_sqrt_2pi * exp_neg_half_z02 * Wide::from_f64(ql_math::normal_mills_ratio(z0));

    let eval_i = |d_sig: Wide| -> Wide {
        let z_shift = z0_w - d_sig;
        let zf = z_shift.to_f64();
        if zf <= 0.0 {
            inv_sqrt_2pi * exp_neg_half_z02 * Wide::from_f64(ql_math::normal_mills_ratio(-zf))
        } else {
            let expo = scaled_exp(d_sig * (d_sig * 0.5 - z0_w));
            let tail =
                inv_sqrt_2pi * exp_neg_half_z02 * Wide::from_f64(ql_math::normal_mills_ratio(zf));
            let diff = expo - tail;
            if diff.hi > 0. { diff } else { Wide::ZERO }
        }
    };

    let i_alpha = eval_i(al_sig);
    let z_beta_w = z0_w - be_sig;
    let z_beta_f = z_beta_w.to_f64();
    let i_beta_drop = if z_beta_f <= 0.0 {
        inv_sqrt_2pi * exp_neg_half_z02 * ql_math::scaled_normal_mills_drop(-z_beta_f, al_sig_f)
    } else {
        // Positive completed-square integral around peak w_peak = z0 - be_sig > 0,
        // with boundary-layer knots resolving 1 - exp(-al_sig * w).
        let pref = scaled_exp(be_sig * (be_sig * 0.5 - z0_w)) * inv_sqrt_2pi;
        let wp = z_beta_f;
        let hi_wp = wp + 9.0;
        let mut p_cands = [0.0_f64; 14];
        let mut npc = 0_usize;
        for v in [
            (wp - 9.0).max(0.0),
            (wp - 3.0).max(0.0),
            wp,
            wp + 3.0,
            hi_wp,
        ] {
            if v > 0.0 && v.is_finite() {
                p_cands[npc] = v;
                npc += 1;
            }
        }
        push_boundary_layer_knots(&mut p_cands, &mut npc, al_sig_f, wp, hi_wp);
        let mut pk = [0.0_f64; 15];
        let npk = build_sorted_knots(&mut p_cands, npc, &mut pk);
        let mut acc = Wide::ZERO;
        for p_idx in 0..(npk - 1) {
            let lo = pk[p_idx];
            let hi = pk[p_idx + 1];
            let half = 0.5 * (hi - lo);
            let mid = 0.5 * (hi + lo);
            for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
                let wf = mid + half * xi;
                let ww = Wide::from_f64(wf);
                let dz = ww - z_beta_w;
                let g = scaled_exp(-dz * dz * 0.5);
                let f1 = -scaled_exp_m1(-al_sig * ww);
                acc = acc + g * f1 * (half * wi);
            }
        }
        pref * acc
    };

    let p_hit = phi_neg_z0 + i_alpha + i_beta_drop;
    if (p_hit - one).hi >= 0. {
        Wide::from_f64(-1.0e100)
    } else {
        scaled_ln_1p(-p_hit)
    }
}

/// Fourier–Bessel eigenfunction dual for the 2D planar wedge (`z <= 1.5` or `z * beta^2 <= pi`),
/// using the positive power series for moderate `(nu, z)` and Olver's uniform asymptotic expansion
/// in 106-bit `Wide` exponents for large `nu` / narrow-wedge (`rho_eff -> -1`) regimes.
fn wedge_bessel_log_survival(
    z_w: Wide,
    beta_w: Wide,
    th0_w: Wide,
    phi0_w: Wide,
    th1_w: Wide,
    phi1_w: Wide,
) -> Wide {
    if z_w.is_zero() || z_w.hi <= 0.0 {
        return Wide::from_f64(-1.0e100);
    }
    let pi_w = wide_pi();
    let nu1_w = pi_w / beta_w;
    let nu1_f = nu1_w.to_f64();
    let z_f = z_w.to_f64();
    let dth_w = wide_abs(th1_w - th0_w);

    let s0_1 = wide_sin_pi_clearance(th0_w, phi0_w, beta_w, 1);
    let s1_1 = wide_sin_pi_clearance(th1_w, phi1_w, beta_w, 1);
    if s0_1.is_zero() || s1_1.is_zero() {
        return Wide::from_f64(-1.0e100);
    }

    if nu1_f >= 28.0 || (nu1_f >= 18.0 && z_f >= 80.0) {
        // Olver uniform asymptotic expansion for I_nu(z) with 106-bit Wide exponents.
        let r1_nz = wide_sqrt_mc(nu1_w * nu1_w + z_w * z_w);
        let zg1 = wide_olvers_g(nu1_w, z_w);
        let (sin_half_dth, _) = wide_sin_cos(dth_w * 0.5);
        let z_one_m_cos = z_w * sin_half_dth * sin_half_dth * 2.0;
        let log_lead =
            scaled_ln((pi_w * 8.0) / (beta_w * beta_w * r1_nz)) * 0.5 + zg1 + z_one_m_cos;

        let s_olv1 = Wide::from_f64(olver_bessel_series(nu1_f, z_f));
        let mut rel_sum = s0_1 * s1_1 * s_olv1;
        for n in 2_u32..=48 {
            let nf = f64::from(n);
            let nun_w = nu1_w * nf;
            let d_zg = wide_olvers_g(nun_w, z_w) - zg1;
            if d_zg.hi < 0.0 && d_zg.to_f64() < -120.0 {
                break;
            }
            let rn_nz = wide_sqrt_mc(nun_w * nun_w + z_w * z_w);
            let ratio_r = wide_sqrt_mc(r1_nz / rn_nz);
            let s_olvn = Wide::from_f64(olver_bessel_series(nun_w.to_f64(), z_f));
            let radial = ratio_r * wide_exp_neg(-d_zg) * s_olvn;
            let s0_n = wide_sin_pi_clearance(th0_w, phi0_w, beta_w, n);
            let s1_n = wide_sin_pi_clearance(th1_w, phi1_w, beta_w, n);
            rel_sum = rel_sum + radial * s0_n * s1_n;
            let bound = radial * s0_1 * s1_1 * (nf * nf);
            if n >= 6 && !rel_sum.is_zero() && bound.exp2 < rel_sum.exp2.saturating_sub(110) {
                break;
            }
        }
        if rel_sum.is_zero() || rel_sum.hi <= 0.0 {
            return Wide::from_f64(-1.0e100);
        }
        return log_lead + scaled_ln(rel_sum);
    }

    // Positive power-series evaluator for moderate (nu, z).
    let half_z_w = z_w * 0.5;
    let log_half_z_w = scaled_ln(half_z_w);
    let lgamma1 = ql_math::lgamma_f64(nu1_f + 1.0);
    let (_, cos_dth_w) = wide_sin_cos(dth_w);
    let log_lead_1 = log_half_z_w * nu1_w - Wide::from_f64(lgamma1) - z_w * cos_dth_w;

    let z2_4 = 0.25 * z_f * z_f;
    let bessel_series = |nu: f64| -> f64 {
        if z2_4 == 0.0 {
            return 1.0;
        }
        let mut term = 1.0;
        let mut sum = 1.0;
        for m in 1_u32..=220 {
            let mf = f64::from(m);
            term *= z2_4 / (mf * (nu + mf));
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        sum
    };

    let mut rel_sum = s0_1 * s1_1 * bessel_series(nu1_f);
    let log_half_z_f = log_half_z_w.to_f64();
    for n in 2_u32..=96 {
        let nf = f64::from(n);
        let nu = nf * nu1_f;
        let d_log = (nu - nu1_f) * log_half_z_f - (ql_math::lgamma_f64(nu + 1.0) - lgamma1);
        if d_log < -100.0 {
            break;
        }
        let radial = Wide::from_f64(d_log.exp() * bessel_series(nu));
        let s0_n = wide_sin_pi_clearance(th0_w, phi0_w, beta_w, n);
        let s1_n = wide_sin_pi_clearance(th1_w, phi1_w, beta_w, n);
        rel_sum = rel_sum + radial * s0_n * s1_n;
        let bound = radial * s0_1 * s1_1 * (nf * nf);
        if n >= 6 && !rel_sum.is_zero() && bound.exp2 < rel_sum.exp2.saturating_sub(62) {
            break;
        }
    }
    if rel_sum.is_zero() || rel_sum.hi <= 0.0 {
        return Wide::from_f64(-1.0e100);
    }
    scaled_ln((pi_w * 4.0) / beta_w) + log_lead_1 + scaled_ln(rel_sum)
}

fn push_u_knee_knots(cands: &mut [f64], len: &mut usize, u_knee: f64, u_max: f64) {
    if !u_knee.is_finite() || u_knee <= 0.0 || u_knee >= u_max {
        return;
    }
    let cap = cands.len();
    for v in [u_knee * 0.25, u_knee, u_knee * 4.0] {
        if *len < cap && v.is_finite() && v > 0.0 && v < u_max {
            cands[*len] = v;
            *len += 1;
        }
    }
    let mut cur = u_knee * 4.0;
    while cur * 8.0 < 0.2 && *len + 8 < cap {
        cur *= 8.0;
        if cur.is_finite() && cur > 0.0 && cur < u_max {
            cands[*len] = cur;
            *len += 1;
        }
    }
}

/// Integrates a Sommerfeld diffraction kernel over sorted `u`-panels using 16-point
/// Gauss–Legendre quadrature, passing `(half * wi * u * exp(-u^2), tanh(q * asinh(u / sqrt(2z))))`
/// to `eval` in fixed panel/node order.
#[inline]
fn integrate_sommerfeld_gl16(
    knots: &[f64],
    q_f: f64,
    inv_sqrt2z: f64,
    mut eval: impl FnMut(f64, f64) -> f64,
) -> f64 {
    let mut acc = 0.0;
    for w in knots.windows(2) {
        let half = 0.5 * (w[1] - w[0]);
        let mid = 0.5 * (w[1] + w[0]);
        for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
            let u = mid + half * xi;
            let th = (q_f * (u * inv_sqrt2z).asinh()).tanh();
            acc += eval(half * wi * u * (-u * u).exp(), th);
        }
    }
    acc
}

/// Evaluates the smooth integration-by-parts Sommerfeld diffraction integral
/// `J(delta) = (2/pi) \int_0^\infty u exp(-u^2) atan(tan(delta/2) / tanh(q asinh(u/sqrt(2z)))) du`
/// in `Wide`, preserving subnormal `delta` via its exact linear limit.
fn wedge_ibp_j_wide(z_f: f64, q_f: f64, delta_w: Wide) -> Wide {
    if delta_w.is_zero() {
        return Wide::ZERO;
    }
    let pi_w = wide_pi();
    let ad_w = wide_abs(delta_w);
    let sgn = if delta_w.hi > 0.0 { 1.0 } else { -1.0 };
    let sqrt2z = (2.0 * z_f).sqrt();
    let inv_sqrt2z = 1.0 / sqrt2z;
    let ad_f = ad_w.to_f64();

    if ad_f * sqrt2z / q_f < 1e-12 {
        let knots = [0.0_f64, 0.2, 0.7, 1.5, 3.0, 5.0, 7.0];
        let acc = integrate_sommerfeld_gl16(&knots, q_f, inv_sqrt2z, |wu, th| wu / th);
        return (ad_w * (sgn * acc)) / pi_w;
    }

    let u_max = 7.0_f64;
    let t = (0.5 * ad_f).tan();
    let mut cands = [0.0_f64; 32];
    let mut nc = 0_usize;
    for v in [0.2, 0.7, 1.5, 3.0, 5.0, u_max] {
        cands[nc] = v;
        nc += 1;
    }
    if t < 0.999_999 {
        let u_knee = sqrt2z * (t.atanh() / q_f).sinh();
        push_u_knee_knots(&mut cands, &mut nc, u_knee, u_max);
    }
    let mut knots = [0.0_f64; 33];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);
    let acc = integrate_sommerfeld_gl16(&knots[..nk], q_f, inv_sqrt2z, |wu, th| wu * t.atan2(th));
    Wide::from_f64(sgn * 2.0 * acc) / pi_w
}

/// Evaluates `I_diff(q*(alpha0 + eta)) - I_diff(q*(alpha0 - eta))` smoothly for a single channel
/// whose endpoints do not cross `delta = 0 (mod 2*pi)`, factoring out `sin(q * eta)` in `Wide`.
fn wedge_ibp_single_channel_diff(
    z_f: f64,
    q_f: f64,
    a_center: Wide,
    b_half: Wide,
    sin_2b_w: Wide,
) -> Wide {
    let (s_ap, c_ap) = wide_sin_cos(a_center + b_half);
    let (s_am, c_am) = wide_sin_cos(a_center - b_half);
    let d0 = (s_ap * s_am).to_f64();
    let c0 = (c_ap * c_am).to_f64();
    let sqrt2z = (2.0 * z_f).sqrt();
    let inv_sqrt2z = 1.0 / sqrt2z;
    let u_max = 7.0_f64;

    let mut cands = [0.0_f64; 32];
    let mut nc = 0_usize;
    for v in [0.2, 0.7, 1.5, 3.0, 5.0, u_max] {
        cands[nc] = v;
        nc += 1;
    }
    if c0 > 1e-30 && d0 > 0.0 {
        let tk = (d0 / c0).sqrt();
        if tk > 0.0 && tk < 0.999_999 {
            let uk = sqrt2z * (tk.atanh() / q_f).sinh();
            push_u_knee_knots(&mut cands, &mut nc, uk, u_max);
        }
    }
    let mut knots = [0.0_f64; 33];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);

    let sin_2b_f = sin_2b_w.to_f64();
    let linear = sin_2b_f.abs() < 1e-10 * d0.abs();
    let acc = integrate_sommerfeld_gl16(&knots[..nk], q_f, inv_sqrt2z, |wu, th| {
        let den = th * th * c0 + d0;
        let f = if linear {
            th / den
        } else {
            (th * sin_2b_f).atan2(den)
        };
        wu * f
    });
    let factor = Wide::from_f64(-2.0) / wide_pi();
    if linear {
        factor * sin_2b_w * acc
    } else {
        factor * acc
    }
}

/// Evaluates the combined 4-term Sommerfeld diffraction survival contribution
/// `(I_diff(q*(pi+sth)) - I_diff(q*(pi+dth))) + (I_diff(q*(pi-sth)) - I_diff(q*(pi-dth)))`
/// when neither channel straddles a shadow boundary, explicitly factoring `sin(q*th0)*sin(q*th1)`
/// in `Wide` so simultaneously tiny endpoint clearances never cancel.
#[allow(clippy::too_many_arguments)]
fn wedge_ibp_combined_4term(
    z_f: f64,
    q_f: f64,
    sin_qpi: f64,
    sin_qth0_w: Wide,
    prod_w: Wide,
    d0_1: f64,
    c0_1: f64,
    d0_2: f64,
    c0_2: f64,
) -> Wide {
    if sin_qpi == 0.0 || prod_w.is_zero() {
        return Wide::ZERO;
    }
    let sqrt2z = (2.0 * z_f).sqrt();
    let inv_sqrt2z = 1.0 / sqrt2z;
    let u_max = 7.0_f64;

    let mut cands = [0.0_f64; 40];
    let mut nc = 0_usize;
    for v in [0.2, 0.7, 1.5, 3.0, 5.0, u_max] {
        cands[nc] = v;
        nc += 1;
    }
    for (d0, c0) in [(d0_1, c0_1), (d0_2, c0_2)] {
        if c0 > 1e-30 && d0 > 0.0 {
            let tk = (d0 / c0).sqrt();
            if tk > 0.0 && tk < 0.999_999 {
                let uk = sqrt2z * (tk.atanh() / q_f).sinh();
                push_u_knee_knots(&mut cands, &mut nc, uk, u_max);
            }
        }
    }
    let mut knots = [0.0_f64; 41];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);

    let prod_f = prod_w.to_f64();
    let sin_2b_f = sin_qth0_w.to_f64();
    let linear = (sin_qpi * prod_f).abs() < 1e-10 * d0_1.min(d0_2);
    let acc = integrate_sommerfeld_gl16(&knots[..nk], q_f, inv_sqrt2z, |wu, th| {
        let th2 = th * th;
        let d1 = th2 * c0_1 + d0_1;
        let d2 = th2 * c0_2 + d0_2;
        let f = if linear {
            th * (1.0 - th2) * sin_qpi / (d1 * d2)
        } else {
            let num = th * (1.0 - th2) * sin_qpi * prod_f;
            let den = d1 * d2 + th2 * sin_2b_f * sin_2b_f;
            num.atan2(den)
        };
        wu * f
    });
    let factor = Wide::from_f64(2.0) / wide_pi();
    if linear {
        factor * prod_w * acc
    } else {
        factor * acc
    }
}

/// Carslaw–Sommerfeld reflection + integration-by-parts diffraction dual for the 2D planar wedge
/// (`z > 1.5` and `z * beta^2 > pi`), evaluated in 106-bit `Wide` with cancellation-free pairing.
#[allow(clippy::too_many_arguments)]
fn wedge_carslaw_sommerfeld_log_survival(
    mut h0_a: Wide,
    mut h1_a: Wide,
    mut h0_b: Wide,
    mut h1_b: Wide,
    mut r0_w: Wide,
    mut r1_w: Wide,
    z_w: Wide,
    beta_w: Wide,
    mut th0_w: Wide,
    mut phi0_w: Wide,
    mut th1_w: Wide,
    mut phi1_w: Wide,
) -> Wide {
    // Canonicalize by wall-swap and time-reversal symmetries so:
    //   0 < th0_w <= th1_w < beta_w, th0_w + th1_w <= beta_w,
    //   sin(th0) = h1_a / r0, sin(th1) = h1_b / r1, sin(phi1) = h0_b / r1.
    let min_th = if (th0_w - th1_w).hi <= 0.0 {
        th0_w
    } else {
        th1_w
    };
    let min_phi = if (phi0_w - phi1_w).hi <= 0.0 {
        phi0_w
    } else {
        phi1_w
    };
    if (min_phi - min_th).hi < 0.0 {
        std::mem::swap(&mut th0_w, &mut phi0_w);
        std::mem::swap(&mut th1_w, &mut phi1_w);
        std::mem::swap(&mut h0_a, &mut h1_a);
        std::mem::swap(&mut h0_b, &mut h1_b);
    }
    if (th1_w - th0_w).hi < 0.0 {
        std::mem::swap(&mut th0_w, &mut th1_w);
        std::mem::swap(&mut phi0_w, &mut phi1_w);
        std::mem::swap(&mut h0_a, &mut h0_b);
        std::mem::swap(&mut h1_a, &mut h1_b);
        std::mem::swap(&mut r0_w, &mut r1_w);
    }

    let pi_w = wide_pi();
    let one = Wide::from_f64(1.0);
    let dth_w = th1_w - th0_w;
    let sth_w = th1_w + th0_w;
    let q_w = pi_w / beta_w;
    let q_f = q_w.to_f64();
    let z_f = z_w.to_f64();
    let (_, cos_half_dth) = wide_sin_cos(dth_w * 0.5);
    let pos_e_shadow = z_w * cos_half_dth * cos_half_dth * 2.0;
    let has_diff = !(pos_e_shadow.hi > 0.0 && pos_e_shadow.exp2 > 13);
    let pref_shadow = wide_exp_neg(pos_e_shadow);

    let gamma1 = h1_a * h1_b * 2.0;
    let gamma2 = h0_a * h0_b * 2.0;
    let cut = Wide::from_f64(1.5);
    if (gamma1 - cut).hi >= 0.0 && (gamma2 - cut).hi >= 0.0 {
        // Rare-hit interior sub-regime: P_hit <= exp(-gamma1) + exp(-gamma2) < 0.45.
        let min_gamma = if (gamma1 - gamma2).hi <= 0.0 {
            gamma1
        } else {
            gamma2
        };
        let min_gamma_f = min_gamma.to_f64();
        let g_minus_free_w = |psi_w: Wide, skip_m0: bool| -> Wide {
            let mut acc = Wide::ZERO;
            if !skip_m0 {
                let aa = wide_abs(psi_w);
                let diff_pi = pi_w - aa;
                if diff_pi.is_zero() {
                    acc = acc + pref_shadow * 0.5;
                } else if diff_pi.hi > 0.0 {
                    let (s_add, _) = wide_sin_cos((aa + dth_w) * 0.5);
                    let (s_sub, _) = wide_sin_cos((aa - dth_w) * 0.5);
                    acc = acc + wide_exp_neg(z_w * s_add * s_sub * 2.0);
                }
            }
            for step in [1_i32, -1_i32] {
                let mut m = step;
                while m.abs() <= 64 {
                    let aa = wide_abs(psi_w + beta_w * f64::from(2 * m));
                    let diff_pi = pi_w - aa;
                    if diff_pi.hi < 0.0 {
                        break;
                    }
                    if diff_pi.is_zero() {
                        acc = acc + pref_shadow * 0.5;
                    } else {
                        let (s_add, _) = wide_sin_cos((aa + dth_w) * 0.5);
                        let (s_sub, _) = wide_sin_cos((aa - dth_w) * 0.5);
                        let pos_ex = z_w * s_add * s_sub * 2.0;
                        if m.abs() >= 2
                            && (pos_ex.exp2 > 13 || pos_ex.to_f64() > min_gamma_f + 150.0)
                        {
                            break;
                        }
                        acc = acc + wide_exp_neg(pos_ex);
                    }
                    m += step;
                }
            }
            if has_diff {
                for b_raw in [q_w * (pi_w + psi_w), q_w * (pi_w - psi_w)] {
                    let delta = wide_wrap_pi(b_raw);
                    let sgn_half = if delta.is_zero() {
                        Wide::ZERO
                    } else if delta.hi > 0.0 {
                        Wide::from_f64(0.5)
                    } else {
                        Wide::from_f64(-0.5)
                    };
                    acc = acc - pref_shadow * (sgn_half - wedge_ibp_j_wide(z_f, q_f, delta));
                }
            }
            acc
        };

        let p_hit = g_minus_free_w(sth_w, false) - g_minus_free_w(dth_w, true);
        if p_hit.hi <= 0.0 {
            return Wide::ZERO;
        }
        if (p_hit - one).hi >= 0.0 {
            return Wide::from_f64(-1.0e100);
        }
        return scaled_ln_1p(-p_hit);
    }

    // Near-barrier / moderate-survival sub-regime: evaluate P_surv directly in 106-bit Wide.
    let same_side = (th1_w - phi1_w).hi <= 0.0;
    let tiny_th0 = (q_w * th0_w).to_f64() < 1e-4;
    let sin_th0 = h1_a / r0_w;
    let (_, cos_th0) = wide_sin_cos(th0_w);
    let mut p_surv = Wide::ZERO;
    let mut straddle_half_steps: i32 = 0;

    let handle_single_m = |m: i32, p_surv: &mut Wide, straddle_half_steps: &mut i32| -> f64 {
        let two_m_beta = beta_w * f64::from(2 * m);
        let am = two_m_beta + dth_w;
        let ap = two_m_beta + sth_w;
        let dm_pi = pi_w - wide_abs(am);
        let dp_pi = pi_w - wide_abs(ap);
        let in_m = dm_pi.hi > 0.0;
        let eq_m = dm_pi.is_zero();
        let in_p = dp_pi.hi > 0.0;
        let eq_p = dp_pi.is_zero();
        if !in_m && !eq_m && !in_p && !eq_p {
            return f64::INFINITY;
        }

        if in_m && in_p {
            let (s_mb, _) = wide_sin_cos(beta_w * f64::from(m));
            let (s_mb_dth, _) = wide_sin_cos(beta_w * f64::from(m) + dth_w);
            let pos_em = z_w * s_mb * s_mb_dth * 2.0;
            let (s_2mb_th1, _) = wide_sin_cos(two_m_beta + th1_w);
            let dem = -(z_w * s_2mb_th1 * sin_th0 * 2.0);
            *p_surv = *p_surv + wide_exp_neg(pos_em) * wide_neg_expm1(dem);
            if pos_em.exp2 > 13 {
                f64::INFINITY
            } else {
                pos_em.to_f64()
            }
        } else if tiny_th0 {
            if in_m {
                let (_, c) = wide_sin_cos(am * 0.5);
                let ex_excess = z_w * c * c * 2.0;
                if has_diff {
                    *p_surv = *p_surv + pref_shadow * scaled_exp_m1(ex_excess);
                }
                *straddle_half_steps += 2;
            } else if eq_m {
                *straddle_half_steps += 1;
            }
            if in_p {
                let (_, c) = wide_sin_cos(ap * 0.5);
                let ex_excess = z_w * c * c * 2.0;
                if has_diff {
                    *p_surv = *p_surv - pref_shadow * scaled_exp_m1(ex_excess);
                }
                *straddle_half_steps -= 2;
            } else if eq_p {
                *straddle_half_steps -= 1;
            }
            if has_diff {
                pos_e_shadow.to_f64()
            } else {
                f64::INFINITY
            }
        } else {
            let mut best = f64::INFINITY;
            if in_m {
                let (s_mb, _) = wide_sin_cos(beta_w * f64::from(m));
                let (s_mb_dth, _) = wide_sin_cos(beta_w * f64::from(m) + dth_w);
                let pos_em = z_w * s_mb * s_mb_dth * 2.0;
                *p_surv = *p_surv + wide_exp_neg(pos_em);
                best = best.min(if pos_em.exp2 > 13 {
                    f64::INFINITY
                } else {
                    pos_em.to_f64()
                });
            } else if eq_m {
                *p_surv = *p_surv + pref_shadow * 0.5;
            }
            if in_p {
                let aa = wide_abs(ap);
                let (s_add, _) = wide_sin_cos((aa + dth_w) * 0.5);
                let (s_sub, _) = wide_sin_cos((aa - dth_w) * 0.5);
                let pos_ep = z_w * s_add * s_sub * 2.0;
                *p_surv = *p_surv - wide_exp_neg(pos_ep);
                best = best.min(if pos_ep.exp2 > 13 {
                    f64::INFINITY
                } else {
                    pos_ep.to_f64()
                });
            } else if eq_p {
                *p_surv = *p_surv - pref_shadow * 0.5;
            }
            best
        }
    };

    if same_side {
        // m = 0 exact survival term: -expm1(-2 * h1_a * h1_b).
        p_surv = p_surv + wide_neg_expm1_neg(gamma1);
        let sin_th1 = h1_b / r1_w;
        let (_, cos_th1) = wide_sin_cos(th1_w);
        for k in 1_i32..=32 {
            let a_w = beta_w * f64::from(2 * k);
            let a_pm = a_w + dth_w;
            let a_pp = a_w + sth_w;
            let a_mm = -a_w + dth_w;
            let a_mp = -a_w + sth_w;
            let all_out = (wide_abs(a_pm) - pi_w).hi > 0.0
                && (wide_abs(a_pp) - pi_w).hi > 0.0
                && (wide_abs(a_mm) - pi_w).hi > 0.0
                && (wide_abs(a_mp) - pi_w).hi > 0.0;
            if all_out {
                break;
            }
            let all_in = (pi_w - wide_abs(a_pm)).hi > 0.0
                && (pi_w - wide_abs(a_pp)).hi > 0.0
                && (pi_w - wide_abs(a_mm)).hi > 0.0
                && (pi_w - wide_abs(a_mp)).hi > 0.0;
            let min_pos_e = if all_in {
                let (s_a, c_a) = wide_sin_cos(a_w);
                let p_w = z_w * c_a * sin_th1 * sin_th0;
                let u_w = z_w * s_a * sin_th1 * cos_th0;
                let v_w = z_w * s_a * cos_th1 * sin_th0;
                let (s_half_a, _) = wide_sin_cos(a_w * 0.5);
                let pos_b =
                    z_w * (s_half_a * s_half_a * cos_th1 * cos_th0 * 2.0 + sin_th1 * sin_th0);
                if u_w.exp2 <= 1 && v_w.exp2 <= 1 && p_w.exp2 <= 1 {
                    let sh = |x: Wide| (scaled_exp_m1(x) - scaled_exp_m1(-x)) * 0.5;
                    let ch = |x: Wide| one + (scaled_exp_m1(x) + scaled_exp_m1(-x)) * 0.5;
                    let q_k = wide_exp_neg(pos_b)
                        * (sh(p_w) * ch(u_w) * ch(v_w) - ch(p_w) * sh(u_w) * sh(v_w))
                        * 4.0;
                    p_surv = p_surv + q_k;
                    if pos_b.exp2 > 13 {
                        f64::INFINITY
                    } else {
                        pos_b.to_f64()
                    }
                } else {
                    let e1 = handle_single_m(k, &mut p_surv, &mut straddle_half_steps);
                    let e2 = handle_single_m(-k, &mut p_surv, &mut straddle_half_steps);
                    e1.min(e2)
                }
            } else {
                let e1 = handle_single_m(k, &mut p_surv, &mut straddle_half_steps);
                let e2 = handle_single_m(-k, &mut p_surv, &mut straddle_half_steps);
                e1.min(e2)
            };
            if k >= 2 && min_pos_e > 150.0 {
                break;
            }
        }
    } else {
        // Opposite-side pairing: (m = k - 1, m = -k) for k >= 1.
        let sin_phi1 = h0_b / r1_w;
        let (_, cos_phi1) = wide_sin_cos(phi1_w);
        for k in 1_i32..=32 {
            let m1 = k - 1;
            let m2 = -k;
            let a1_m = beta_w * f64::from(2 * m1) + dth_w;
            let a1_p = beta_w * f64::from(2 * m1) + sth_w;
            let a2_m = beta_w * f64::from(2 * m2) + dth_w;
            let a2_p = beta_w * f64::from(2 * m2) + sth_w;
            let all_out = (wide_abs(a1_m) - pi_w).hi > 0.0
                && (wide_abs(a1_p) - pi_w).hi > 0.0
                && (wide_abs(a2_m) - pi_w).hi > 0.0
                && (wide_abs(a2_p) - pi_w).hi > 0.0;
            if all_out {
                break;
            }
            let all_in = (pi_w - wide_abs(a1_m)).hi > 0.0
                && (pi_w - wide_abs(a1_p)).hi > 0.0
                && (pi_w - wide_abs(a2_m)).hi > 0.0
                && (pi_w - wide_abs(a2_p)).hi > 0.0;
            let min_pos_e = if all_in {
                let c_w = beta_w * f64::from(2 * k - 1);
                let (s_c, c_c) = wide_sin_cos(c_w);
                let two_p = z_w * c_c * sin_phi1 * sin_th0 * 2.0;
                let two_u = z_w * s_c * sin_phi1 * cos_th0 * 2.0;
                let two_v = z_w * s_c * cos_phi1 * sin_th0 * 2.0;
                let (s_m1b, _) = wide_sin_cos(beta_w * f64::from(m1));
                let (s_m1b_dth, _) = wide_sin_cos(beta_w * f64::from(m1) + dth_w);
                let pos_em = z_w * s_m1b * s_m1b_dth * 2.0;
                if two_p.exp2 <= 1 && two_u.hi >= 0.0 && two_v.hi >= 0.0 {
                    let q_k = wide_exp_neg(pos_em)
                        * (wide_neg_expm1_neg(two_u) * wide_neg_expm1_neg(two_v)
                            - scaled_exp_m1(two_p) * (wide_exp_neg(two_u) + wide_exp_neg(two_v)));
                    p_surv = p_surv + q_k;
                    if pos_em.exp2 > 13 {
                        f64::INFINITY
                    } else {
                        pos_em.to_f64()
                    }
                } else {
                    let e1 = handle_single_m(m1, &mut p_surv, &mut straddle_half_steps);
                    let e2 = handle_single_m(m2, &mut p_surv, &mut straddle_half_steps);
                    e1.min(e2)
                }
            } else {
                let e1 = handle_single_m(m1, &mut p_surv, &mut straddle_half_steps);
                let e2 = handle_single_m(m2, &mut p_surv, &mut straddle_half_steps);
                e1.min(e2)
            };
            if k >= 2 && min_pos_e > 150.0 {
                break;
            }
        }
    }

    if has_diff {
        if !tiny_th0 {
            let mut diff_val = Wide::ZERO;
            for sign_s in [1.0_f64, -1.0_f64] {
                let dp = wide_wrap_pi(q_w * (pi_w + sth_w * sign_s));
                let dm = wide_wrap_pi(q_w * (pi_w + dth_w * sign_s));
                let sp = if dp.is_zero() {
                    Wide::ZERO
                } else if dp.hi > 0.0 {
                    Wide::from_f64(0.5)
                } else {
                    Wide::from_f64(-0.5)
                };
                let sm = if dm.is_zero() {
                    Wide::ZERO
                } else if dm.hi > 0.0 {
                    Wide::from_f64(0.5)
                } else {
                    Wide::from_f64(-0.5)
                };
                diff_val = diff_val
                    + ((sp - wedge_ibp_j_wide(z_f, q_f, dp))
                        - (sm - wedge_ibp_j_wide(z_f, q_f, dm)));
            }
            p_surv = p_surv + pref_shadow * diff_val;
        } else {
            let a_pi = q_w * pi_w * 0.5;
            let c_half = q_w * th1_w * 0.5;
            let b_half = q_w * th0_w * 0.5;
            let (s1p, c1p) = wide_sin_cos(a_pi + c_half + b_half);
            let (s1m, c1m) = wide_sin_cos(a_pi + c_half - b_half);
            let (s2p, c2p) = wide_sin_cos(a_pi - c_half + b_half);
            let (s2m, c2m) = wide_sin_cos(a_pi - c_half - b_half);
            let d0_1 = (s1p * s1m).to_f64();
            let d0_2 = (s2p * s2m).to_f64();

            if d0_1 > 0.0 && d0_2 > 0.0 && straddle_half_steps == 0 {
                let (sin_qpi_w, _) = wide_sin_cos(q_w * pi_w);
                let (sin_qth0_w, _) = wide_sin_cos(q_w * th0_w);
                let sin_qth1_w = if same_side {
                    wide_sin_cos(q_w * th1_w).0
                } else {
                    wide_sin_cos(q_w * phi1_w).0
                };
                let prod_w = sin_qth0_w * sin_qth1_w;
                let comb = wedge_ibp_combined_4term(
                    z_f,
                    q_f,
                    sin_qpi_w.to_f64(),
                    sin_qth0_w,
                    prod_w,
                    d0_1,
                    (c1p * c1m).to_f64(),
                    d0_2,
                    (c2p * c2m).to_f64(),
                );
                p_surv = p_surv + pref_shadow * comb;
            } else {
                // Use the exact same `2*m*beta` integer shift as `handle_single_m` so signs match bit-for-bit.
                let beta_f = beta_w.to_f64();
                for sign_s in [1.0_f64, -1.0_f64] {
                    // Shadow boundary occurs where `2*m*beta + psi == -sign_s * pi`.
                    let m_near = ((-sign_s * std::f64::consts::PI - dth_w.to_f64())
                        / (2.0 * beta_f))
                        .round() as i32;
                    let two_m_beta = beta_w * f64::from(2 * m_near);
                    let dp_raw = q_w * (pi_w + (two_m_beta + sth_w) * sign_s);
                    let dm_raw = q_w * (pi_w + (two_m_beta + dth_w) * sign_s);
                    let crossed_zero = (dp_raw.hi * dm_raw.hi <= 0.0)
                        && (wide_abs(dp_raw).to_f64() + wide_abs(dm_raw).to_f64() < 0.1);
                    if crossed_zero {
                        let sp = if dp_raw.is_zero() {
                            0
                        } else if dp_raw.hi > 0.0 {
                            1
                        } else {
                            -1
                        };
                        let sm = if dm_raw.is_zero() {
                            0
                        } else if dm_raw.hi > 0.0 {
                            1
                        } else {
                            -1
                        };
                        straddle_half_steps += sp - sm;
                        p_surv = p_surv
                            - pref_shadow
                                * (wedge_ibp_j_wide(z_f, q_f, dp_raw)
                                    - wedge_ibp_j_wide(z_f, q_f, dm_raw));
                    } else {
                        let a_c = a_pi + c_half * sign_s;
                        let b_c = b_half * sign_s;
                        let (sin_2bc, _) = wide_sin_cos(q_w * th0_w * sign_s);
                        let ch_diff = wedge_ibp_single_channel_diff(z_f, q_f, a_c, b_c, sin_2bc);
                        p_surv = p_surv + pref_shadow * ch_diff;
                    }
                }
                if straddle_half_steps != 0 {
                    p_surv = p_surv + pref_shadow * (0.5 * f64::from(straddle_half_steps));
                }
            }
        }
    }

    if p_surv.is_zero() || p_surv.hi <= 0.0 {
        Wide::from_f64(-1.0e100)
    } else if (p_surv - one).hi >= 0.0 {
        Wide::ZERO
    } else {
        scaled_ln(p_surv)
    }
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
    let one = Wide::from_f64(1.0);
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
        let da = h0_a - h1_a;
        let db = h0_b - h1_b;
        if (da.hi < 0.0 && db.hi > 0.0) || (da.hi > 0.0 && db.hi < 0.0) {
            return crossing_collinear_log_survival(h0_a, h1_a, h0_b, h1_b);
        }
        let (min_a, min_b) = if da.hi < 0.0 || (da.is_zero() && db.hi <= 0.0) {
            (h0_a, h0_b)
        } else {
            (h1_a, h1_b)
        };
        return single_cell_log_survival(min_a, min_b, one);
    }
    if rho_eff <= -1.0 + 1e-12 {
        // Doob / Anderson (1960) projective time change u(t) = t*H_b / ((1-t)*H_a + t*H_b)
        // maps the linear trapezoid -(1-t)*h0_a - t*h0_b < B(t) < (1-t)*h1_a + t*h1_b
        // onto a unit-width corridor with variance dv = 1 / (H_a * H_b).
        let h_a = h0_a + h1_a;
        let h_b = h0_b + h1_b;
        let d0 = h0_a / h_a;
        let u0 = h1_a / h_a;
        let d1 = h0_b / h_b;
        let u1 = h1_b / h_b;
        return corridor_cell_log_survival(d0, u0, d1, u1, one, d1 - d0, one / (h_a * h_b));
    }

    let rho_w = Wide::from_f64(rho_eff);
    let one_m_rho = one - rho_w;
    let one_p_rho = one + rho_w;
    let sin_beta_w = wide_sqrt_mc(one_m_rho * one_p_rho);
    let beta_w = wide_atan_pos(wide_sqrt_mc(one_p_rho / one_m_rho)) * 2.0;

    let ux_from_h = |h0: Wide, h1: Wide| -> Wide {
        if rho_eff > 0.0 {
            ((h0 - h1) + one_m_rho * h1) / sin_beta_w
        } else {
            (h0 + h1 * (-rho_eff)) / sin_beta_w
        }
    };
    let ux0_w = ux_from_h(h0_a, h1_a);
    let ux1_w = ux_from_h(h0_b, h1_b);
    let r0_w = wide_sqrt_mc(ux0_w * ux0_w + h1_a * h1_a);
    let r1_w = wide_sqrt_mc(ux1_w * ux1_w + h1_b * h1_b);
    let z_w = r0_w * r1_w;

    // Exact 106-bit (theta, beta - theta) pair anchored at the nearer wall (`min(th, beta - th) <= beta/2 < pi/2`).
    let angle_pair = |h0: Wide, h1: Wide| -> (Wide, Wide) {
        if (h1 - h0).hi <= 0.0 {
            let x_adj = ((h0 - h1) + one_m_rho * h1) / sin_beta_w;
            let th = wide_atan_pos(h1 / x_adj);
            (th, beta_w - th)
        } else {
            let x_adj = ((h1 - h0) + one_m_rho * h0) / sin_beta_w;
            let phi = wide_atan_pos(h0 / x_adj);
            (beta_w - phi, phi)
        }
    };
    let (th0_w, phi0_w) = angle_pair(h0_a, h1_a);
    let (th1_w, phi1_w) = angle_pair(h0_b, h1_b);

    let z_beta2 = z_w * beta_w * beta_w;
    if (z_w - Wide::from_f64(1.5)).hi <= 0.0 || (z_beta2 - wide_pi()).hi <= 0.0 {
        wedge_bessel_log_survival(z_w, beta_w, th0_w, phi0_w, th1_w, phi1_w)
    } else {
        wedge_carslaw_sommerfeld_log_survival(
            h0_a, h1_a, h0_b, h1_b, r0_w, r1_w, z_w, beta_w, th0_w, phi0_w, th1_w, phi1_w,
        )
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
