use ql_terminal::{DeskWorkstation, ScenarioKind, TERMINAL_CLI_USAGE, parse_terminal_cli_args};
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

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
    let cli = match parse_terminal_cli_args(std::env::args().skip(1)) {
        Ok(Some(cli)) => cli,
        Ok(None) => {
            println!("{TERMINAL_CLI_USAGE}");
            return;
        }
        Err(error) => {
            eprintln!("error: {error}\n{TERMINAL_CLI_USAGE}");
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
    let n = if cli.dump_frame {
        1
    } else {
        cli.frames.unwrap_or(1)
    };
    let interactive = cli.frames.is_some() && !cli.dump_frame;
    let _screen = if interactive && !cli.plain {
        Some(AlternateScreen::enter())
    } else {
        None
    };
    for _ in 0..n {
        let frame = ws.step_tick();
        if interactive && !cli.plain && io::stdout().write_all(b"\x1b[H\x1b[2J").is_err() {
            return;
        }
        let rendered = ws.render_dashboard(&frame, !cli.plain);
        if io::stdout().write_all(rendered.as_bytes()).is_err() {
            return;
        }
        let _ = io::stdout().flush();
        if interactive {
            thread::sleep(Duration::from_millis(50));
        }
    }
}
