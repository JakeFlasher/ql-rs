use crate::harness::{
    BenchConfig, ComparisonRow, checked_max_error, configured_counts, patch_row_parity,
    run_comparison,
};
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
            scale.max(1).saturating_mul(8)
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

pub(super) fn run_dual4_comparison<const M: usize, FScalar, FDual>(
    label: (&'static str, &'static str),
    size_and_tolerance: (usize, f64),
    x0: [f64; 4],
    h: f64,
    use_black_box: bool,
    scalar_fn: FScalar,
    dual_fn: FDual,
) -> ComparisonRow
where
    FScalar: Fn([f64; 4]) -> [f64; M],
    FDual: Fn([f64; 4]) -> [Dual<4>; M],
{
    let (id, description) = label;
    let (scale, tol) = size_and_tolerance;
    let input = |x| {
        if use_black_box {
            std::hint::black_box(x)
        } else {
            x
        }
    };
    let scalar = |x| scalar_fn(input(x));
    let dual = || dual_fn(input(x0));
    let bumps = || {
        x0.into_iter().enumerate().map(|(lane, x)| {
            let mut up = x0;
            let mut down = x0;
            up[lane] = x + h;
            down[lane] = x - h;
            (lane, scalar(up), scalar(down))
        })
    };

    let baseline = || {
        let mut value = scalar(x0).iter().sum::<f64>();
        for (_, up, down) in bumps() {
            value += (up.iter().sum::<f64>() - down.iter().sum::<f64>()) / (2. * h);
        }
        value
    };
    let sota = || {
        dual()
            .iter()
            .map(|v| v.val + v.d.iter().sum::<f64>())
            .sum::<f64>()
    };
    let cfg = batched_config(scale);
    let mut row = run_comparison(id, description, cfg, tol, baseline, sota);
    if cfg.samples == 0 {
        return row;
    }

    // Keep component checks outside the timed checksum, where signs can cancel.
    let ad = dual();
    let mut error = checked_max_error(
        id,
        scalar(x0).iter().zip(&ad).map(|(&x, y)| (x - y.val).abs()),
    );
    for (lane, up, down) in bumps() {
        error = error.max(checked_max_error(
            id,
            (0..M).map(|j| {
                let fd = (up[j] - down[j]) / (2. * h);
                (fd - ad[j].d[lane]).abs()
            }),
        ));
    }
    patch_row_parity(&mut row, error);
    row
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
            super::macros_and_helpers::run_dual4_comparison(
                ($id, $desc),
                (scale, $tol),
                $x0,
                $h,
                $use_black_box,
                |x| [$workloads(x)],
                |x| [$workloads(super::macros_and_helpers::dual4_variables(x))],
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
            super::macros_and_helpers::run_dual4_comparison::<$m, _, _>(
                ($id, $desc),
                (scale, $tol),
                $x0,
                $h,
                true,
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
