use ql_benches::{publish_benchmarks, run_all_benchmarks, validate_benchmark_report};
#[derive(Debug, Clone, PartialEq, Eq)]
struct Cli {
    scale: usize,
    write_report: bool,
    check_report: Option<std::path::PathBuf>,
}

fn parse_cli() -> Result<Option<Cli>, String> {
    let mut scale = 5;
    let mut write_report = false;
    let mut check_report = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--check-report" => {
                check_report = Some(args.next().ok_or("--check-report requires a path")?.into());
            }
            "--write-report" => write_report = true,
            "--scale" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--scale requires a positive integer".to_owned())?;
                scale = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --scale value: {value}"))?;
                if scale == 0 {
                    return Err("--scale must be greater than zero".to_owned());
                }
            }
            "--help" | "-h" => {
                println!("Usage: ql-benches [--scale N] [--write-report]");
                println!("  --scale N       repeat each timing workload N times (default: 5)");
                println!("  --write-report  write the canonical BENCHMARK_RESULTS.md");
                println!(
                    "  --check-report PATH  validate a published report without running benchmarks"
                );
                return Ok(None);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    if write_report && check_report.is_some() {
        return Err("--check-report cannot write reports".into());
    }
    Ok(Some(Cli {
        scale,
        write_report,
        check_report,
    }))
}

fn main() {
    let cli = match parse_cli() {
        Ok(Some(cli)) => cli,
        Ok(None) => return,
        Err(error) => {
            eprintln!(
                "error: {error}\nUsage: ql-benches [--scale N] [--write-report] [--check-report PATH]"
            );
            std::process::exit(2);
        }
    };
    let result = (|| -> Result<(), String> {
        if let Some(path) = cli.check_report {
            let document =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            validate_benchmark_report(&document)?;
            println!("canonical benchmark registry and report shape verified");
            return Ok(());
        }
        publish_benchmarks(&run_all_benchmarks(cli.scale), cli.write_report)
    })();
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
