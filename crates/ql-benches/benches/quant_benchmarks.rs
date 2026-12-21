fn main() -> std::process::ExitCode {
    // Cargo appends its own --bench flag to the requested arguments.
    ql_benches::run_benchmark_cli(std::env::args().skip(1).filter(|arg| arg != "--bench"))
}
