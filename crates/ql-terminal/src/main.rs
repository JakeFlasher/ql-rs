use ql_terminal::{
    DeskWorkstation, ScenarioKind, TERMINAL_CLI_USAGE, parse_terminal_cli_args, render_desk_frame,
};
use std::io::{self, Write};
use std::thread;
use std::time::Duration;

const ALL_SCENARIOS: [ScenarioKind; 6] = [
    ScenarioKind::Normal,
    ScenarioKind::RatesPlus50Bp,
    ScenarioKind::CurveInversion,
    ScenarioKind::EquityCrashMinus15Pct,
    ScenarioKind::CreditWideningPlus100Bp,
    ScenarioKind::StagflationPlus150Bp,
];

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
    if let Some(desk) = cli.desk {
        let scenarios: Vec<ScenarioKind> = if cli.snapshot {
            ALL_SCENARIOS.to_vec()
        } else {
            vec![cli.scenario.unwrap_or(ScenarioKind::Normal)]
        };
        for scenario in scenarios {
            match render_desk_frame(desk, scenario, cli.plain) {
                Ok(rendered) => {
                    if io::stdout().write_all(rendered.as_bytes()).is_err() {
                        return;
                    }
                }
                Err(error) => {
                    eprintln!("error rendering desk `{}`: {error}", desk.as_str());
                    std::process::exit(1);
                }
            }
        }
        let _ = io::stdout().flush();
        return;
    }
    let mut ws = DeskWorkstation::new();
    if cli.snapshot {
        for scenario in ALL_SCENARIOS {
            ws.set_scenario(scenario);
            let frame = ws.step_tick();
            let rendered = ws.render_dashboard(&frame, !cli.plain);
            if io::stdout().write_all(rendered.as_bytes()).is_err() {
                return;
            }
        }
        return;
    }
    if let Some(scenario) = cli.scenario {
        ws.set_scenario(scenario);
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
