use std::cell::Cell;
use std::fmt::Write as FmtWrite;
use std::hint::black_box;
use std::time::Instant;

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
    out.push_str(
        "| Benchmark ID | Architectural Comparison | Legacy Baseline (ns/op) | ql-rs SOTA (ns/op) | Speedup (x) | Parity Diff |\n|---|---|---:|---:|---:|---:|\n",
    );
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
