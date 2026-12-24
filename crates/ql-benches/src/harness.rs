use std::cell::Cell;
use std::fmt::Write as FmtWrite;
use std::hint::black_box;
use std::time::Instant;

const TABLE_HEADER: &str = "| Benchmark ID | Architectural Comparison | Rust Baseline (ns/op) | Optimized Rust (ns/op) | Speedup (x) | Parity Diff |";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BenchConfig {
    pub warmup_iters: usize,
    pub samples: usize,
    pub iters_per_sample: usize,
}

impl BenchConfig {
    pub(crate) fn one_per_sample(warmup_iters: usize, samples: usize) -> Self {
        let (warmup_iters, samples) = configured_counts(warmup_iters, samples);
        Self {
            warmup_iters,
            samples,
            iters_per_sample: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComparisonRow {
    pub id: &'static str,
    pub description: &'static str,
    pub baseline_median_ns: f64,
    pub baseline_iqr_ns: f64,
    pub sota_median_ns: f64,
    pub sota_iqr_ns: f64,
    pub speedup: f64,
    pub max_abs_diff: f64,
    pub parity_diff: f64,
    /// Numerical parity status is explicit so test harnesses never infer it
    /// from a wall-clock metric.
    pub parity_ok: bool,
    pub parity_tol: f64,
    /// Coarse category (the leading suite number) for report consumers.
    pub category: String,
}

thread_local! {
    static CONFIG_OVERRIDE: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
}

struct ConfigOverrideGuard {
    previous: Option<(usize, usize)>,
}

impl Drop for ConfigOverrideGuard {
    fn drop(&mut self) {
        CONFIG_OVERRIDE.with(|slot| slot.set(self.previous));
    }
}

/// Run a suite with a temporary warmup/sample configuration.  This keeps the
/// default release benchmark thorough while allowing deterministic, fast
/// parity checks during `cargo test`.
pub fn with_config_override<R>(warmup_iters: usize, samples: usize, f: impl FnOnce() -> R) -> R {
    let previous = CONFIG_OVERRIDE.with(|slot| slot.replace(Some((warmup_iters, samples))));
    let _guard = ConfigOverrideGuard { previous };
    f()
}

pub(crate) fn configured_counts(default_warmup: usize, default_samples: usize) -> (usize, usize) {
    CONFIG_OVERRIDE
        .with(|slot| slot.get())
        .unwrap_or((default_warmup, default_samples))
}

fn sorted_median(values: &[f64]) -> f64 {
    let n = values.len();
    values[(n - 1) / 2].midpoint(values[n / 2])
}

pub(crate) fn timing_stats(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    (sorted_median(samples), samples[3 * n / 4] - samples[n / 4])
}

/// Returns the median and IQR in ns/op and the last result. The first
/// nonfinite result, including during warmup, persists for the parity check.
pub fn measure_ns<F: FnMut() -> f64>(cfg: BenchConfig, mut f: F) -> (f64, f64, f64) {
    if cfg.samples == 0 || cfg.iters_per_sample == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut last = 0.0_f64;
    let mut run = || {
        let value = black_box(f());
        if last.is_finite() {
            last = value;
        }
    };
    for _ in 0..cfg.warmup_iters {
        run();
    }
    let mut samples = Vec::with_capacity(cfg.samples);
    for _ in 0..cfg.samples {
        let start = Instant::now();
        for _ in 0..cfg.iters_per_sample {
            run();
        }
        let elapsed = start.elapsed();
        samples.push(elapsed.as_nanos() as f64 / cfg.iters_per_sample as f64);
    }
    let (median, iqr) = timing_stats(&mut samples);
    (median, iqr, last)
}

pub fn run_comparison<B, S>(
    id: &'static str,
    description: &'static str,
    cfg: BenchConfig,
    tol: f64,
    baseline: B,
    sota: S,
) -> ComparisonRow
where
    B: FnMut() -> f64,
    S: FnMut() -> f64,
{
    run_comparison_ordered(id, description, cfg, tol, false, baseline, sota)
}

pub(crate) fn run_single_sample_pair<B, S>(
    id: &'static str,
    description: &'static str,
    scale: usize,
    tol: f64,
    baseline: B,
    sota: S,
) -> ComparisonRow
where
    B: FnMut() -> f64,
    S: FnMut() -> f64,
{
    let default_samples = scale.clamp(1, 5);
    let (warmup_iters, samples) = configured_counts(1, default_samples);
    run_comparison(
        id,
        description,
        BenchConfig {
            warmup_iters,
            samples,
            iters_per_sample: scale.max(1),
        },
        tol,
        baseline,
        sota,
    )
}

pub(crate) fn batched_config(scale: usize) -> BenchConfig {
    let (warmup_iters, samples) = configured_counts(1, 3);
    let effective_scale = if samples == 1 {
        scale.max(1)
    } else {
        scale.max(1).saturating_mul(128)
    };
    BenchConfig {
        warmup_iters,
        samples,
        iters_per_sample: if samples <= 3 {
            effective_scale
        } else {
            effective_scale.saturating_mul(8)
        },
    }
}

/// Compare N-parameter central finite differences (2N + 1 scalar evaluations)
/// against single-pass `Dual<N>` forward AD, hoisting specs via `FnMut`,
/// preventing constant folding with `black_box`, and checking every output and
/// partial derivative componentwise via `patch_row_parity`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dual_fd_comparison<const N: usize, const M: usize, FScalar, FDual>(
    id: &'static str,
    description: &'static str,
    cfg: BenchConfig,
    tol: f64,
    x0: [f64; N],
    h: [f64; N],
    mut scalar_eval: FScalar,
    mut dual_eval: FDual,
) -> ComparisonRow
where
    FScalar: FnMut([f64; N]) -> [f64; M],
    FDual: FnMut([ql_ad::Dual<N>; N]) -> [ql_ad::Dual<N>; M],
{
    let mut row = {
        let mut baseline = || {
            let x = black_box(x0);
            let step = black_box(h);
            let base = scalar_eval(x);
            let mut acc = base.iter().sum::<f64>();
            for lane in 0..N {
                let mut up = x;
                let mut dn = x;
                up[lane] += step[lane];
                dn[lane] -= step[lane];
                let vu = scalar_eval(up);
                let vd = scalar_eval(dn);
                let inv = 0.5 / step[lane];
                for j in 0..M {
                    acc += (vu[j] - vd[j]) * inv;
                }
            }
            acc
        };
        let mut sota = || {
            let x = black_box(x0);
            let xd: [ql_ad::Dual<N>; N] =
                std::array::from_fn(|i| ql_ad::Dual::<N>::variable(x[i], i));
            let out = dual_eval(xd);
            let mut acc = 0.0;
            for v in &out {
                acc += v.val;
                for &d in &v.d {
                    acc += d;
                }
            }
            acc
        };
        run_comparison(id, description, cfg, tol, &mut baseline, &mut sota)
    };
    if cfg.samples == 0 || cfg.iters_per_sample == 0 {
        return row;
    }

    // Componentwise parity check outside the timed loop across all M outputs
    // and all M * N partial derivatives.
    let base = scalar_eval(x0);
    let xd: [ql_ad::Dual<N>; N] = std::array::from_fn(|i| ql_ad::Dual::<N>::variable(x0[i], i));
    let ad = dual_eval(xd);
    let mut max_err = checked_max_error(id, base.iter().zip(&ad).map(|(&b, a)| (b - a.val).abs()));
    for lane in 0..N {
        let mut up = x0;
        let mut dn = x0;
        up[lane] += h[lane];
        dn[lane] -= h[lane];
        let vu = scalar_eval(up);
        let vd = scalar_eval(dn);
        let inv = 0.5 / h[lane];
        let lane_err = checked_max_error(
            id,
            (0..M).map(|j| {
                let fd = (vu[j] - vd[j]) * inv;
                (fd - ad[j].d[lane]).abs()
            }),
        );
        max_err = max_err.max(lane_err);
    }
    assert!(
        max_err <= tol,
        "benchmark {id} componentwise AD vs FD parity failed: max_err={max_err:.3e}, tol={tol:.3e}"
    );
    patch_row_parity(&mut row, max_err);
    row
}

// Keep the marker and the repeated workload together, including on empty rows.
macro_rules! repeatability {
    (@prefix) => { "Repeatability only · " };
    ($id:literal, $description:literal, $scale:expr, $tol:expr, $f:expr $(,)?) => {{
        let workload = $f;
        $crate::harness::run_single_sample_pair(
            $id,
            concat!($crate::harness::repeatability!(@prefix), $description),
            $scale,
            $tol,
            workload,
            workload,
        )
    }};
}

pub(crate) use repeatability;

impl ComparisonRow {
    fn comparison_speedup(&self) -> Option<f64> {
        (!self.description.starts_with(repeatability!(@prefix))).then_some(self.speedup)
    }
}

pub(crate) fn zero_sample_row(
    id: &'static str,
    description: &'static str,
    tol: f64,
) -> ComparisonRow {
    ComparisonRow {
        id,
        description,
        baseline_median_ns: 0.0,
        baseline_iqr_ns: 0.0,
        sota_median_ns: 0.0,
        sota_iqr_ns: 0.0,
        speedup: 0.0,
        max_abs_diff: f64::NAN,
        parity_diff: f64::NAN,
        parity_ok: false,
        parity_tol: tol,
        category: id.split('_').next().unwrap_or_default().to_string(),
    }
}

// Validate each component before f64::max can discard a NaN.
pub(crate) fn checked_max_error(label: &str, errors: impl Iterator<Item = f64>) -> f64 {
    let mut max = 0.0_f64;
    for (i, error) in errors.enumerate() {
        assert!(
            error.is_finite() && error >= 0.0,
            "{label}[{i}] invalid error {error}"
        );
        max = max.max(error);
    }
    max
}

pub(crate) fn max_abs_diff(label: &str, baseline: &[f64], optimized: &[f64]) -> f64 {
    assert_eq!(baseline.len(), optimized.len(), "{label} observation count");
    checked_max_error(
        label,
        baseline.iter().zip(optimized).map(|(a, b)| (a - b).abs()),
    )
}

pub(crate) fn patch_row_parity(row: &mut ComparisonRow, extra_max_diff: f64) {
    // A nonfinite component or an empty comparison cannot be rescued by f64::max.
    row.parity_ok &= (0.0..=row.parity_tol).contains(&extra_max_diff);
    if extra_max_diff.is_nan() || extra_max_diff > row.max_abs_diff {
        row.max_abs_diff = extra_max_diff;
    }
    row.parity_diff = row.max_abs_diff;
}

macro_rules! def_ordered_forwarders {
    ($($(#[$meta:meta])* $name:ident => $ordered:ident),* $(,)?) => {
        $(
            $(#[$meta])*
            pub fn $name(scale: usize) -> $crate::harness::ComparisonRow {
                $ordered(scale, false)
            }
        )*
    };
}

pub(crate) use def_ordered_forwarders;

#[doc(hidden)]
pub fn run_comparison_ordered<B, S>(
    id: &'static str,
    description: &'static str,
    cfg: BenchConfig,
    tol: f64,
    reversed: bool,
    baseline: B,
    sota: S,
) -> ComparisonRow
where
    B: FnMut() -> f64,
    S: FnMut() -> f64,
{
    if cfg.samples == 0 || cfg.iters_per_sample == 0 {
        return zero_sample_row(id, description, tol);
    }
    let (base, optimized) = if reversed {
        let optimized = measure_ns(cfg, sota);
        (measure_ns(cfg, baseline), optimized)
    } else {
        let base = measure_ns(cfg, baseline);
        (base, measure_ns(cfg, sota))
    };
    let (base_median, base_iqr, base_value) = base;
    let (sota_median, sota_iqr, sota_value) = optimized;
    let diff = (base_value - sota_value).abs();
    assert!(
        diff <= tol,
        "benchmark {id} parity failed: baseline={base_value:.17e}, sota={sota_value:.17e}, diff={diff:.3e}, tol={tol:.3e}"
    );
    let parity_ok = diff.is_finite() && diff <= tol;
    ComparisonRow {
        id,
        description,
        baseline_median_ns: base_median,
        baseline_iqr_ns: base_iqr,
        sota_median_ns: sota_median,
        sota_iqr_ns: sota_iqr,
        speedup: base_median / sota_median.max(1e-9),
        max_abs_diff: diff,
        parity_diff: diff,
        parity_ok,
        parity_tol: tol,
        category: id.split('_').next().unwrap_or_default().to_string(),
    }
}

pub fn format_markdown_table(rows: &[ComparisonRow]) -> String {
    let mut out = String::with_capacity(256 + rows.len() * 160);
    out.push_str(TABLE_HEADER);
    out.push_str("\n|---|---|---:|---:|---:|---:|\n");
    for row in rows {
        let speedup = row
            .comparison_speedup()
            .map_or_else(|| "—".to_owned(), |ratio| format!("{ratio:.2}x"));
        writeln!(
            out,
            "| {} | {} | {:.2} (IQR {:.2}) | {:.2} (IQR {:.2}) | {speedup} | {:.3e} |",
            row.id,
            row.description,
            row.baseline_median_ns,
            row.baseline_iqr_ns,
            row.sota_median_ns,
            row.sota_iqr_ns,
            row.max_abs_diff,
        )
        .expect("writing to String cannot fail");
    }
    out
}

/// Complete scorecard shared by the executable and Cargo benchmark entry point.
pub fn format_benchmark_report(rows: &[ComparisonRow]) -> Result<String, String> {
    let last = rows.last().ok_or("no benchmark results")?;
    for row in rows {
        let tolerance = 0.0..=row.parity_tol;
        if !row.parity_ok
            || !row.parity_tol.is_finite()
            || !tolerance.contains(&row.parity_diff)
            || !tolerance.contains(&row.max_abs_diff)
        {
            return Err(format!("benchmark {} parity failed", row.id));
        }
        if [
            row.baseline_median_ns,
            row.baseline_iqr_ns,
            row.sota_median_ns,
            row.sota_iqr_ns,
            row.speedup,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(format!("benchmark {} has invalid timings", row.id));
        }
    }
    let mut speedups: Vec<_> = rows
        .iter()
        .filter_map(ComparisonRow::comparison_speedup)
        .collect();
    let summary = if speedups.is_empty() {
        "No distinct implementations were compared.".to_owned()
    } else {
        speedups.sort_by(f64::total_cmp);
        let n = speedups.len();
        let sum = speedups.iter().sum::<f64>();
        let mean = if sum.is_finite() {
            sum / n as f64
        } else {
            let max = speedups[n - 1];
            max * (speedups.iter().map(|x| x / max).sum::<f64>() / n as f64)
        };
        format!(
            "Speedups range from **{:.2}x** to **{:.2}x** (median **{:.2}x**, mean **{mean:.2}x**, n = {n}).",
            speedups[0],
            speedups[n - 1],
            sorted_median(&speedups),
        )
    };
    Ok(format!(
        "# ql-rs Quantitative Performance Benchmarks\n\nGenerated by `ql-benches`.\n\n{}\nSummary: {} benchmark suites. {summary} All parity checks pass their domain tolerances. Latest suite parity is **{:.3e}**.\n",
        format_markdown_table(rows),
        rows.len(),
        last.parity_diff,
    ))
}

/// Write a generated scorecard to the requested path.
pub fn write_benchmark_report(
    path: &std::path::Path,
    rows: &[ComparisonRow],
) -> std::io::Result<()> {
    let document = format_benchmark_report(rows)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
    std::fs::write(path, document)
}

/// Print results; replace the generated scorecard only when explicitly requested.
pub fn publish_benchmarks(rows: &[ComparisonRow], write: bool) -> Result<(), String> {
    let document = format_benchmark_report(rows)?;
    print!("{document}");
    if write {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("BENCHMARK_RESULTS.md");
        std::fs::write(&path, document)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }
    Ok(())
}
