use ql_terminal::{DeskWorkstation, ScenarioKind};
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone, Copy)]
struct Cli {
    plain: bool,
    snapshot: bool,
    frames: Option<usize>,
}

fn parse_cli() -> Result<Option<Cli>, String> {
    let mut plain = false;
    let mut snapshot = false;
    let mut frames = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--plain" => {
                plain = true;
                snapshot = true;
            }
            "--dump-frame" => snapshot = true,
            "--snapshot" => snapshot = true,
            "--frames" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--frames requires a non-negative integer".to_owned())?;
                frames = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| format!("invalid --frames value: {value}"))?,
                );
            }
            "--help" | "-h" => {
                println!("Usage: ql-terminal [--plain] [--dump-frame] [--snapshot] [--frames N]");
                println!("  --plain       render a plain-text snapshot");
                println!("  --dump-frame  render one snapshot for machine capture");
                println!("  --snapshot    render all built-in scenarios once");
                println!("  --frames N    render N interactive frames");
                return Ok(None);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(Some(Cli {
        plain,
        snapshot,
        frames,
    }))
}

struct AlternateScreen;
impl AlternateScreen {
    fn enter() -> Self {
        let _ = io::stdout().write_all(b"\x1b[?1049h\x1b[?25l");
        let _ = io::stdout().flush();
        Self
    }
}
impl Drop for AlternateScreen {
    fn drop(&mut self) {
        let _ = io::stdout().write_all(b"\x1b[?25h\x1b[?1049l");
        let _ = io::stdout().flush();
    }
}

fn main() {
    let cli = match parse_cli() {
        Ok(Some(cli)) => cli,
        Ok(None) => return,
        Err(error) => {
            eprintln!(
                "error: {error}\nUsage: ql-terminal [--plain] [--dump-frame] [--snapshot] [--frames N]"
            );
            std::process::exit(2);
        }
    };
    let mut ws = DeskWorkstation::new();
    if cli.snapshot {
        for scenario in [
            ScenarioKind::Normal,
            ScenarioKind::RatesPlus50Bp,
            ScenarioKind::EquityCrashMinus15Pct,
            ScenarioKind::CreditWideningPlus100Bp,
            ScenarioKind::StagflationPlus150Bp,
        ] {
            ws.set_scenario(scenario);
            let frame = ws.step_tick();
            let rendered = ws.render_dashboard(&frame, !cli.plain);
            if io::stdout().write_all(rendered.as_bytes()).is_err() {
                return;
            }
        }
        return;
    }
    let n = cli.frames.unwrap_or(1);
    let _screen = if cli.frames.is_some() {
        Some(AlternateScreen::enter())
    } else {
        None
    };
    for _ in 0..n {
        let frame = ws.step_tick();
        if cli.frames.is_some() && io::stdout().write_all(b"\x1b[H\x1b[2J").is_err() {
            return;
        }
        let rendered = ws.render_dashboard(&frame, !cli.plain);
        if io::stdout().write_all(rendered.as_bytes()).is_err() {
            return;
        }
        let _ = io::stdout().flush();
        if cli.frames.is_some() {
            thread::sleep(Duration::from_millis(50));
        }
    }
}
