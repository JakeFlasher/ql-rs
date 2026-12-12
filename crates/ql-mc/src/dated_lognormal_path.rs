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
                let exponent = -(d_prev * d_next * 2.) / Wide::from_f64(dv);
                if !(exponent.hi < 0. && exponent.exp2 > 13) {
                    if exponent.to_f64() >= -0.5 {
                        let one_minus_p = -scaled_exp_m1(exponent);
                        total_log_surv = total_log_surv + scaled_ln(one_minus_p);
                    } else {
                        let p_k = scaled_exp(exponent);
                        total_log_surv = total_log_surv + scaled_ln_1p(-p_k);
                    }
                }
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
