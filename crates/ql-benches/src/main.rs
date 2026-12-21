fn main() -> std::process::ExitCode {
    ql_benches::run_benchmark_cli(std::env::args().skip(1))
}
