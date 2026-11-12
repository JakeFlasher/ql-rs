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

pub fn measure_ns<F: FnMut() -> f64>(cfg: BenchConfig, mut f: F) -> (f64, f64, f64) {
    for _ in 0..cfg.warmup_iters {
        black_box(f());
    }
    if cfg.samples == 0 || cfg.iters_per_sample == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut samples = Vec::with_capacity(cfg.samples);
    let mut last = 0.0;
    for _ in 0..cfg.samples {
        let start = Instant::now();
        for _ in 0..cfg.iters_per_sample {
            last = black_box(f());
        }
        let elapsed = start.elapsed();
        samples.push(elapsed.as_nanos() as f64 / cfg.iters_per_sample as f64);
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median = if n % 2 == 0 {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    } else {
        samples[n / 2]
    };
    let iqr = samples[3 * n / 4] - samples[n / 4];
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

pub(crate) fn run_comparison_ordered<B, S>(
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
        return ComparisonRow {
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
        };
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
        writeln!(
            out,
            "| {} | {} | {:.2} (IQR {:.2}) | {:.2} (IQR {:.2}) | {:.2}x | {:.3e} |",
            row.id,
            row.description,
            row.baseline_median_ns,
            row.baseline_iqr_ns,
            row.sota_median_ns,
            row.sota_iqr_ns,
            row.speedup,
            row.max_abs_diff,
        )
        .expect("writing to String cannot fail");
    }
    out
}

/// Complete scorecard shared by the executable and Cargo benchmark entry point.
pub fn format_benchmark_report(rows: &[ComparisonRow]) -> Result<String, String> {
    let last = rows.last().ok_or("no benchmark results")?;
    if rows.iter().any(|row| !row.parity_ok) {
        return Err("benchmark parity failed".into());
    }
    let mut speedups: Vec<_> = rows.iter().map(|r| r.speedup).collect();
    speedups.sort_by(f64::total_cmp);
    let mean = speedups.iter().sum::<f64>() / speedups.len() as f64;
    Ok(format!(
        "# ql-rs Quantitative Performance Benchmarks\n\nGenerated by `cargo run -p ql-benches --release --locked -- --write-report --scale 5`.\n\n{}\nSummary: {} benchmark suites; speedups range from **{:.2}x** to **{:.2}x** (median **{:.2}x**, mean **{:.2}x**). All parity checks pass their domain tolerances; latest suite parity is **{:.3e}**.\n",
        format_markdown_table(rows),
        rows.len(),
        speedups[0],
        speedups[speedups.len() - 1],
        speedups[speedups.len() / 2],
        mean,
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
    print!("{}", format_benchmark_report(rows)?);
    if write {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("BENCHMARK_RESULTS.md");
        write_benchmark_report(&path, rows)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_order_and_empty_input_preserve_semantics() {
        for reversed in [false, true] {
            for (samples, iters_per_sample) in [(2, 3), (0, 3), (2, 0)] {
                let calls = std::cell::RefCell::new(Vec::new());
                let row = run_comparison_ordered(
                    "ordered",
                    "ordered",
                    BenchConfig {
                        warmup_iters: 1,
                        samples,
                        iters_per_sample,
                    },
                    0.0,
                    reversed,
                    || {
                        calls.borrow_mut().push('B');
                        7.0
                    },
                    || {
                        calls.borrow_mut().push('O');
                        7.0
                    },
                );
                if samples == 0 || iters_per_sample == 0 {
                    assert!(calls.borrow().is_empty());
                    assert!(!row.parity_ok && row.parity_diff.is_nan());
                    assert_eq!(row.speedup, 0.0);
                } else {
                    let order = if reversed { ['O', 'B'] } else { ['B', 'O'] };
                    let expected: Vec<_> = order
                        .into_iter()
                        .flat_map(|side| std::iter::repeat_n(side, 7))
                        .collect();
                    assert_eq!(*calls.borrow(), expected);
                    assert!(row.parity_ok);
                    assert_eq!((row.max_abs_diff, row.parity_diff), (0.0, 0.0));
                    assert!(row.baseline_median_ns > 0.0 && row.sota_median_ns > 0.0);
                    assert_eq!(row.speedup, row.baseline_median_ns / row.sota_median_ns);
                }
            }
        }
    }
}
