use crate::harness::{BenchConfig, ComparisonRow, configured_counts, run_comparison};
use ql_ad::Dual;
use ql_time::Date;

pub(super) fn config(scale: usize) -> BenchConfig {
    let (warmup_iters, samples) = configured_counts(1, 3);
    BenchConfig {
        warmup_iters,
        samples,
        // Larger sample sets use more repetitions to amortize timer cost.
        // Repetition does not change the fixed numerical workload.
        iters_per_sample: if samples <= 3 {
            scale.max(1)
        } else {
            scale.max(1) * 8
        },
    }
}

pub(super) fn batched_config(scale: usize) -> BenchConfig {
    // One-sample parity checks need no repeated timer-amortization workload.
    config(if configured_counts(1, 3).1 == 1 {
        scale
    } else {
        scale.saturating_mul(128)
    })
}

// Seed inside each evaluator closure so an outlined Fn shim cannot hide
// the identity derivatives from the inlined workload. Numerical inputs stay opaque.
#[inline(always)]
pub(super) fn dual4_variables(values: [f64; 4]) -> [Dual<4>; 4] {
    std::array::from_fn(|i| Dual::variable(values[i], i))
}

pub(super) fn run_dual4_array_comparison<const M: usize, FScalar, FDual>(
    label: (&'static str, &'static str),
    scale: usize,
    tol: f64,
    x0: [f64; 4],
    h: f64,
    scalar_fn: FScalar,
    dual_fn: FDual,
) -> ComparisonRow
where
    FScalar: Fn([f64; 4]) -> [f64; M],
    FDual: Fn([f64; 4]) -> [Dual<4>; M],
{
    let (id, description) = label;
    let baseline = || {
        let f = |x: [f64; 4]| {
            scalar_fn(std::hint::black_box(x))
                .iter()
                .copied()
                .sum::<f64>()
        };
        let mut z = f(x0);
        for i in 0..4 {
            let mut u = x0;
            let mut d = x0;
            u[i] += h;
            d[i] -= h;
            z += (f(u) - f(d)) / (2.0 * h);
        }
        z
    };
    let sota = || {
        let values = std::hint::black_box(x0);
        dual_fn(values)
            .iter()
            .map(|v| v.val + v.d.iter().sum::<f64>())
            .sum::<f64>()
    };
    // Batch sub-microsecond kernels equally on both sides to amortize timer noise.
    run_comparison(id, description, batched_config(scale), tol, baseline, sota)
}

pub(super) fn run_dual4_scalar_comparison<FScalar, FDual>(
    label: (&'static str, &'static str),
    size_and_tolerance: (usize, f64),
    x0: [f64; 4],
    h: f64,
    use_black_box: bool,
    scalar_fn: FScalar,
    dual_fn: FDual,
) -> ComparisonRow
where
    FScalar: Fn([f64; 4]) -> f64,
    FDual: Fn([f64; 4]) -> Dual<4>,
{
    let (id, description) = label;
    let (scale, tol) = size_and_tolerance;
    let baseline = || {
        let eval = |x: [f64; 4]| {
            if use_black_box {
                scalar_fn(std::hint::black_box(x))
            } else {
                scalar_fn(x)
            }
        };
        let mut z = eval(x0);
        for i in 0..4 {
            let mut u = x0;
            let mut d = x0;
            u[i] += h;
            d[i] -= h;
            z += (eval(u) - eval(d)) / (2.0 * h);
        }
        z
    };
    let sota = || {
        let values = if use_black_box {
            std::hint::black_box(x0)
        } else {
            x0
        };
        let out = dual_fn(values);
        out.val + out.d.iter().sum::<f64>()
    };
    // Batch sub-microsecond kernels equally on both sides to amortize timer noise.
    run_comparison(id, description, batched_config(scale), tol, baseline, sota)
}

macro_rules! def_dual4_benchmark {
    ($bench_fn:ident => $id:literal, $desc:literal, $tol:expr, $workloads:ident) => {
        super::macros_and_helpers::def_dual4_benchmark!(
            $bench_fn => $id,
            $desc,
            $tol,
            [0.5_f64, 0.4_f64, 0.3_f64, 0.6_f64],
            1e-5_f64,
            true,
            $workloads
        );
    };
    (
        $bench_fn:ident => $id:literal,
        $desc:literal,
        $tol:expr,
        $x0:expr,
        $h:expr,
        $use_black_box:expr,
        $workloads:ident
    ) => {
        /// Compares forward-mode AD against central finite differences.
        pub fn $bench_fn(scale: usize) -> $crate::harness::ComparisonRow {
            super::macros_and_helpers::run_dual4_scalar_comparison(
                ($id, $desc),
                (scale, $tol),
                $x0,
                $h,
                $use_black_box,
                $workloads,
                |x| $workloads(super::macros_and_helpers::dual4_variables(x)),
            )
        }
    };
    ([$m:literal] $bench_fn:ident => $id:literal, $desc:literal, $tol:expr, $workloads:ident) => {
        super::macros_and_helpers::def_dual4_benchmark!(
            [$m] $bench_fn => $id,
            $desc,
            $tol,
            [0.2, -0.1, 0.3, -0.2],
            1e-5,
            $workloads
        );
    };
    (
        [$m:literal] $bench_fn:ident => $id:literal,
        $desc:literal,
        $tol:expr,
        $x0:expr,
        $h:expr,
        $workloads:ident
    ) => {
        /// Compares forward-mode AD against central finite differences.
        pub fn $bench_fn(scale: usize) -> $crate::harness::ComparisonRow {
            super::macros_and_helpers::run_dual4_array_comparison::<$m, _, _>(
                ($id, $desc),
                scale,
                $tol,
                $x0,
                $h,
                $workloads,
                |x| $workloads(super::macros_and_helpers::dual4_variables(x)),
            )
        }
    };
}

pub(super) use def_dual4_benchmark;

pub(super) fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).expect("benchmark date")
}
