//! Offline quantitative-finance benchmarks and numerical parity workloads.
#![doc(hidden)]

mod catalog;
pub mod harness;
pub use catalog::*;
pub use harness::{
    BenchConfig, ComparisonRow, format_benchmark_report, format_markdown_table, publish_benchmarks,
    run_comparison, write_benchmark_report,
};
