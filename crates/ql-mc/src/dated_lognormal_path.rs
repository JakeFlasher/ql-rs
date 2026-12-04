//! Joint lognormal increments for deterministic payout-measure carry and
//! Black variance term structures. Fixing dates need not be model knots.
mod sampling;
use crate::{CorrelationRootKind, MultiAssetMcError, SampleError, dated_path_root};
use ql_ad::ScaledJetCoeff as Wide;
use ql_instruments::{
    DatedEquityIndex, DatedEquityMarketError, EquityDiscountCurve, EquityVarianceCurve,
};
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
        self.fill(z, out, &mut vec![0.; self.spots.len()])
    }
    fn fill(&self, z: &[f64], out: &mut [f64], low: &mut [f64]) -> Result<()> {
        let n = self.spots.len();
        if z.len() != self.normal_count() || self.dates.len().checked_mul(n) != Some(out.len()) {
            return Err(EquityPathError::Shape);
        }
        if z.iter().any(|z| !z.is_finite()) {
            return Err(EquityPathError::Numerical);
        }
        out.fill(0.);
        let mut prev = None;
        for (c, shocks) in self.cells.iter().zip(z.chunks_exact(n)) {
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
                for (&a, &z) in c.loadings[i].iter().zip(shocks) {
                    let az = a * z;
                    add(az);
                    add(a.mul_add(z, -az));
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
        self.log_increments(z, out)?;
        Ok(EquityPathScenario {
            market: self,
            inc: out,
            z,
        })
    }
}

/// Market observation rows with their joint process. For ranked claims use
/// relative log changes: subtracting two separately rounded log marks can
/// spuriously tie even when one asset outperforms on every sample path.
#[derive(Clone, Copy, Debug)]
pub struct EquityPathScenario<'a> {
    market: &'a DatedLognormalPath,
    inc: &'a [f64],
    z: &'a [f64],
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
        for (c, z) in p.cells[start..end]
            .iter()
            .zip(self.z[start * n..end * n].chunks_exact(n))
        {
            // Cancel common drift and shock coefficients *before* rounding,
            // not after applying the two nearly identical Gaussian rows.
            let d = (of(c.forward_log[i]) - of(c.forward_log[j]))
                + (of(c.forward_low[i]) - of(c.forward_low[j]));
            sum = sum + d - (of(c.variance[i]) - of(c.variance[j])) * 0.5;
            for ((&a, &b), &v) in c.loadings[i].iter().zip(&c.loadings[j]).zip(z) {
                sum = sum + (of(a) - of(b)) * v;
            }
        }
        Ok(sum)
    }
}
