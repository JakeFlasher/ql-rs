use ql_terminal::{
    DeskWorkstation, ScenarioKind, TERMINAL_CLI_USAGE, parse_terminal_cli_args, render_desk_frame,
};
use std::io::{self, Write};
use std::process::ExitCode;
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

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr(), "error writing frame: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> io::Result<ExitCode> {
    let args = std::env::args_os().skip(1).map(|arg| {
        arg.into_string()
            .unwrap_or_else(|raw| raw.to_string_lossy().into_owned())
    });
    let cli = match parse_terminal_cli_args(args) {
        Ok(Some(cli)) => cli,
        Ok(None) => {
            writeln!(io::stdout(), "{TERMINAL_CLI_USAGE}")?;
            return Ok(ExitCode::SUCCESS);
        }
        Err(error) => {
            let _ = writeln!(io::stderr(), "error: {error}\n{TERMINAL_CLI_USAGE}");
            return Ok(ExitCode::from(2));
        }
    };
    let interactive = cli.frames.is_some() && !cli.snapshot && !cli.dump_frame;
    let selected = cli.scenario.unwrap_or(ScenarioKind::Normal);
    let scenarios = if cli.snapshot {
        &ALL_SCENARIOS[..]
    } else {
        std::slice::from_ref(&selected)
    };
    let count = if interactive {
        cli.frames.unwrap_or(1)
    } else {
        scenarios.len()
    };
    let mut workstation = None;
    let mut rendered = String::new();
    let mut last_desk_scenario = None;
    let _screen = (interactive && !cli.plain && count != 0).then(AlternateScreen::enter);
    let mut stdout = io::stdout().lock();
    for &scenario in scenarios.iter().cycle().take(count) {
        if let Some(desk) = cli.desk {
            // Standalone desks are fixed for the duration of a CLI scenario.
            if last_desk_scenario != Some(scenario) {
                rendered = match render_desk_frame(desk, scenario, cli.plain) {
                    Ok(frame) => frame,
                    Err(error) => {
                        let _ = writeln!(
                            io::stderr(),
                            "error rendering desk `{}`: {error}",
                            desk.as_str()
                        );
                        return Ok(ExitCode::FAILURE);
                    }
                };
                last_desk_scenario = Some(scenario);
            }
        } else {
            let ws = workstation.get_or_insert_with(DeskWorkstation::new);
            ws.set_scenario(scenario);
            let frame = ws.step_tick();
            rendered = ws.render_dashboard(&frame, !cli.plain);
        }
        if interactive && !cli.plain {
            stdout.write_all(b"\x1b[H\x1b[2J")?;
        }
        stdout.write_all(rendered.as_bytes())?;
        stdout.flush()?;
        if interactive {
            thread::sleep(Duration::from_millis(50));
        }
    }
    Ok(ExitCode::SUCCESS)
}
