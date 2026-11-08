use ql_benches::{publish_benchmarks, run_all_benchmarks};

fn main() {
    // Cargo supplies its own benchmark arguments; retain the permissive adapter.
    let write = std::env::args().skip(1).any(|arg| arg == "--write-report");
    if let Err(error) = publish_benchmarks(&run_all_benchmarks(5), write) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
