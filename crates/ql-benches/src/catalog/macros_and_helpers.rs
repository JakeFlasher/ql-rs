use crate::harness::{
    BenchConfig, ComparisonRow, catalog_config, checked_max_error, patch_row_parity, run_comparison,
};
use ql_ad::Dual;
use ql_time::Date;
use std::hint::black_box;

pub(super) fn config(scale: usize) -> BenchConfig {
    catalog_config(scale, 1)
}

// Seed inside each evaluator closure so an outlined Fn shim cannot hide
// the identity derivatives from the inlined workload. Numerical inputs stay opaque.
#[inline(always)]
pub(super) fn dual4_variables(values: [f64; 4]) -> [Dual<4>; 4] {
    std::array::from_fn(|i| Dual::variable(values[i], i))
}

// Keep the public scalar workloads' left-to-right additions, including the
// order of the four tangent reductions.
#[inline]
pub(super) fn sum_terms<T: ql_ad::Real, const M: usize>(parts: [T; M]) -> T {
    parts[1..].iter().fold(parts[0], |sum, term| sum + *term)
}

pub(super) fn run_dual4_comparison<const M: usize, const SUM_FIRST: bool, FScalar, FDual>(
    label: (&'static str, &'static str),
    size_and_tolerance: (usize, f64),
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
    let (scale, tol) = size_and_tolerance;
    let scalar = |x| scalar_fn(black_box(x));
    let dual = || dual_fn(black_box(x0));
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
        let values = dual();
        let checksum = |v: &Dual<4>| v.val + v.d.iter().sum::<f64>();
        if SUM_FIRST {
            checksum(&sum_terms(values))
        } else {
            values.iter().map(checksum).sum::<f64>()
        }
    };
    let cfg = catalog_config(scale, 128);
    let mut row = run_comparison(id, description, cfg, tol, baseline, sota);
    if cfg.samples == 0 {
        return row;
    }

    // Keep component checks outside the timed checksum, where signs can cancel.
    let ad = dual();
    let ad_terms = || ad.into_iter().chain(SUM_FIRST.then(|| sum_terms(ad)));
    let terms = |v: [f64; M]| v.into_iter().chain(SUM_FIRST.then(|| sum_terms(v)));
    let mut error = checked_max_error(
        id,
        terms(scalar(x0))
            .zip(ad_terms())
            .map(|(x, y)| (x - y.val).abs()),
    );
    for (lane, up, down) in bumps() {
        let errors = terms(up)
            .zip(terms(down))
            .zip(ad_terms())
            .map(|((u, d), y)| {
                let fd = (u - d) / (2. * h);
                (fd - y.d[lane]).abs()
            });
        error = error.max(checked_max_error(id, errors));
    }
    patch_row_parity(&mut row, error);
    row
}

macro_rules! def_dual4_benchmark {
    ($bench_fn:ident => $id:literal, $desc:literal, $tol:expr, $workloads:ident = $terms:ident) => {
        super::macros_and_helpers::def_dual4_benchmark!(
            $bench_fn => $id,
            $desc,
            $tol,
            [0.5_f64, 0.4_f64, 0.3_f64, 0.6_f64],
            1e-5_f64,
            $workloads = $terms
        );
    };
    (
        $bench_fn:ident => $id:literal,
        $desc:literal,
        $tol:expr,
        $x0:expr,
        $h:expr,
        $workloads:ident = $terms:ident
    ) => {
        /// Returns the weighted sum of the benchmark's model contributions.
        #[inline(always)]
        pub fn $workloads<T: ql_ad::Real>(x: [T; 4]) -> T {
            super::macros_and_helpers::sum_terms($terms(x))
        }

        /// Compares forward-mode AD against central finite differences.
        pub fn $bench_fn(scale: usize) -> $crate::harness::ComparisonRow {
            super::macros_and_helpers::run_dual4_comparison::<_, true, _, _>(
                ($id, $desc),
                (scale, $tol),
                $x0,
                $h,
                $terms,
                |x| $terms(super::macros_and_helpers::dual4_variables(x)),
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
            super::macros_and_helpers::run_dual4_comparison::<$m, false, _, _>(
                ($id, $desc),
                (scale, $tol),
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
