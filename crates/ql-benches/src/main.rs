use ql_benches::{publish_benchmarks, run_all_benchmarks};

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cli {
    scale: usize,
    write_report: bool,
}

fn parse_cli() -> Result<Option<Cli>, String> {
    let mut scale = 5;
    let mut write_report = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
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
                println!("  --scale N       set repetitions or fixture size by suite (default 5)");
                println!("  --write-report  write the canonical BENCHMARK_RESULTS.md");
                return Ok(None);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(Cli {
        scale,
        write_report,
    }))
}

fn main() {
    let cli = match parse_cli() {
        Ok(Some(cli)) => cli,
        Ok(None) => return,
        Err(error) => {
            eprintln!("error: {error}\nUsage: ql-benches [--scale N] [--write-report]");
            std::process::exit(2);
        }
    };
    let result = publish_benchmarks(&run_all_benchmarks(cli.scale), cli.write_report);
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
