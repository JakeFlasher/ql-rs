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
    let (warmup, samples) = CONFIG_OVERRIDE
        .with(|slot| slot.get())
        .unwrap_or((default_warmup, default_samples));

    // Timing gates run alongside the workspace's release tests, so a three
    // sample/one-iteration probe is too sensitive to scheduler contention.
    // Increase the sample count only for the opt-in gate; normal parity tests
    // retain their fast deterministic configuration.
    if std::env::var_os("QL_RUN_TIMING_GATES").is_some() {
        (warmup.max(3), samples.max(5))
    } else {
        (warmup, samples)
    }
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
    let (base_median, base_iqr, base_value) = measure_ns(cfg, baseline);
    let (sota_median, sota_iqr, sota_value) = measure_ns(cfg, sota);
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
    crate::validate_suite_registry(rows)?;
    for row in rows {
        if !row.parity_ok
            || !row.max_abs_diff.is_finite()
            || row.max_abs_diff < 0.0
            || !row.parity_tol.is_finite()
            || row.parity_tol < 0.0
            || row.max_abs_diff > row.parity_tol
            || !row.parity_diff.is_finite()
            || [row.baseline_median_ns, row.sota_median_ns, row.speedup]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
            || [row.baseline_iqr_ns, row.sota_iqr_ns]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(format!("invalid benchmark timing/parity: {}", row.id));
        }
    }
    let mut speedups: Vec<_> = rows.iter().map(|r| r.speedup).collect();
    speedups.sort_by(f64::total_cmp);
    let mean = speedups.iter().sum::<f64>() / speedups.len() as f64;
    let document = format!(
        "# ql-rs Quantitative Performance Benchmarks\n\nGenerated by `python3 -B scripts/sync_benchmarks.py --execute`.\n\n{}\nSummary: {} benchmark suites; speedups range from **{:.2}x** to **{:.2}x** (median **{:.2}x**, mean **{:.2}x**). All parity checks pass their domain tolerances; latest suite parity is **{:.3e}**.\n",
        format_markdown_table(rows),
        rows.len(),
        speedups[0],
        speedups[speedups.len() - 1],
        speedups[speedups.len() / 2],
        mean,
        rows.last()
            .expect("validated nonempty registry")
            .parity_diff,
    );
    validate_benchmark_report(&document)?;
    Ok(document)
}

/// Validate published IDs against the source-owned registry, without measuring timings.
/// Fresh numerical parity is checked by the runner, not inferred from this document.
pub fn validate_benchmark_report(document: &str) -> Result<(), String> {
    let mut lines = document.lines();
    if !lines.by_ref().any(|line| line == TABLE_HEADER) {
        return Err("missing benchmark table header".into());
    }
    if lines.next() != Some("|---|---|---:|---:|---:|---:|") {
        return Err("invalid benchmark table separator".into());
    }
    let mut speedups = Vec::with_capacity(crate::SUITE_COUNT);
    let mut last_parity = 0.0;
    for expected in crate::ALL_SUITES {
        let line = lines.next().ok_or("missing benchmark row")?;
        let fields: Vec<_> = line.split('|').map(str::trim).collect();
        if fields.len() != 8
            || !fields[0].is_empty()
            || !fields[7].is_empty()
            || fields[1] != expected
            || fields[2].is_empty()
        {
            return Err(format!(
                "malformed or out-of-order benchmark row: {expected}"
            ));
        }
        for field in [fields[3], fields[4]] {
            let (median, iqr) = field.split_once(" (IQR ").ok_or("invalid timing cell")?;
            let iqr = iqr.strip_suffix(')').ok_or("invalid IQR cell")?;
            for (value, positive) in [(median, true), (iqr, false)] {
                let value: f64 = value.parse().map_err(|_| "invalid timing number")?;
                if !value.is_finite() || value < 0.0 || (positive && value == 0.0) {
                    return Err("invalid timing value".into());
                }
            }
        }
        let speedup: f64 = fields[5]
            .strip_suffix('x')
            .ok_or("invalid speedup cell")?
            .parse()
            .map_err(|_| "invalid speedup")?;
        let parity: f64 = fields[6].parse().map_err(|_| "invalid parity")?;
        if !speedup.is_finite() || speedup <= 0.0 || !parity.is_finite() || parity < 0.0 {
            return Err("invalid speedup/parity value".into());
        }
        speedups.push(speedup);
        last_parity = parity;
    }
    if lines.next() != Some("") {
        return Err("unexpected extra benchmark rows".into());
    }
    let summary = lines.next().ok_or("missing benchmark summary")?;
    if !summary.starts_with(&format!(
        "Summary: {} benchmark suites;",
        crate::SUITE_COUNT
    )) {
        return Err("missing or inconsistent benchmark summary".into());
    }
    let parts: Vec<_> = summary.split("**").collect();
    if parts.len() != 11
        || parts[0]
            != format!(
                "Summary: {} benchmark suites; speedups range from ",
                crate::SUITE_COUNT
            )
        || parts[2] != " to "
        || parts[4] != " (median "
        || parts[6] != ", mean "
        || parts[8] != "). All parity checks pass their domain tolerances; latest suite parity is "
        || parts[10] != "."
    {
        return Err("malformed benchmark summary".into());
    }
    speedups.sort_by(f64::total_cmp);
    let expected = [
        speedups[0],
        speedups[speedups.len() - 1],
        speedups[speedups.len() / 2],
        speedups.iter().sum::<f64>() / speedups.len() as f64,
        last_parity,
    ];
    for (index, expected) in expected.into_iter().enumerate() {
        let cell = parts[2 * index + 1];
        let value: f64 = if index < 4 {
            cell.strip_suffix('x').ok_or("invalid summary speedup")?
        } else {
            cell
        }
        .parse()
        .map_err(|_| "invalid summary number")?;
        // Stored table cells are rounded to two decimal places.
        if !value.is_finite() || (value - expected).abs() > if index < 4 { 0.011 } else { 0.0 } {
            return Err("inconsistent benchmark summary".into());
        }
    }
    Ok(())
}

/// Atomically replace the canonical scorecard, retaining any text after its summary.
pub fn write_benchmark_report(
    path: &std::path::Path,
    rows: &[ComparisonRow],
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let mut document =
        format_benchmark_report(rows).map_err(|e| Error::new(ErrorKind::InvalidInput, e))?;
    match std::fs::read_to_string(path) {
        Ok(old) => {
            // Do not guess the footer boundary of a malformed document.
            validate_benchmark_report(&old).map_err(|e| Error::new(ErrorKind::InvalidData, e))?;
            let header_line = old
                .lines()
                .position(|line| line == TABLE_HEADER)
                .expect("validated table header");
            // Header, separator, registered rows, blank line and summary.
            let footer_start: usize = old
                .split_inclusive('\n')
                .take(header_line + crate::SUITE_COUNT + 4)
                .map(str::len)
                .sum();
            document.push_str(&old[footer_start..]);
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let temporary = path.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| {
        if let Ok(metadata) = path.metadata() {
            file.set_permissions(metadata.permissions())?;
        }
        file.write_all(document.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Render stdout normally; publish only on an explicit flag or presence of the environment switch.
pub fn publish_benchmarks(rows: &[ComparisonRow], write: bool) -> Result<(), String> {
    let document = format_benchmark_report(rows)?;
    print!("{document}");
    if write || std::env::var_os("QL_WRITE_BENCH_REPORT").is_some() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("BENCHMARK_RESULTS.md");
        write_benchmark_report(&path, rows)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    }
    Ok(())
}
