fn main() -> std::process::ExitCode {
    // Cargo appends its own --bench flag to the requested arguments.
    ql_benches::run_benchmark_cli(
        ql_benches::benchmark_process_args().filter(|arg| arg != "--bench"),
    )
}
