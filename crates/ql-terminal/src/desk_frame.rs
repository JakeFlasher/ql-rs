//! Shared `pub(crate)` 96-column ASCII box-frame writer, default valuation date,
//! and cross-asset desk scenario/live-market input helpers.

use crate::prelude::*;
use crate::{ScenarioKind, finite_clamp};
use std::fmt::{self, Write as _};

/// Default valuation date `2026-02-02` (infallible epoch day count).
pub(crate) const DEFAULT_REF_DATE: Date = Date::from_days(20_486);

/// Standard 96-column width for standalone institutional desk ASCII frames.
pub(crate) const DESK_FRAME_WIDTH: usize = 96;

#[inline]
pub(crate) fn ensure(ok: bool, msg: &'static str) -> Result<(), &'static str> {
    if ok { Ok(()) } else { Err(msg) }
}

/// Deterministic 96-column plain-ASCII box writer shared across standalone desks.
pub(crate) struct DeskBoxFrame {
    out: String,
    buf: String,
}

impl DeskBoxFrame {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            out: String::with_capacity(cap),
            buf: String::with_capacity(DESK_FRAME_WIDTH),
        }
    }

    pub(crate) fn sep(&mut self, ch: char) {
        self.out.push('+');
        self.out
            .extend(std::iter::repeat_n(ch, DESK_FRAME_WIDTH - 2));
        self.out.push_str("+\n");
    }

    pub(crate) fn put(&mut self, args: fmt::Arguments<'_>) {
        self.buf.clear();
        let _ = self.buf.write_fmt(args);
        const WIDTH: usize = DESK_FRAME_WIDTH - 4;
        if self.buf.len() > WIDTH {
            // Never leave part of a number looking like a complete quote.
            const MARK: &str = " [truncated]";
            let end = self.buf.floor_char_boundary(WIDTH - MARK.len());
            self.buf
                .truncate(self.buf[..end].rfind(char::is_whitespace).unwrap_or(0));
            self.buf.push_str(MARK);
        }
        self.out.push_str("| ");
        self.out.push_str(&self.buf);
        self.out
            .extend(std::iter::repeat_n(' ', WIDTH - self.buf.len()));
        self.out.push_str(" |\n");
    }

    pub(crate) fn metric(&mut self, scenario: ScenarioKind, tab: usize, score: f64) {
        self.put(format_args!(
            "SCENARIO: {:<22} |  TAB #{tab} LIVE METRIC: {score:>+12.4} (mixed units)",
            scenario.label()
        ));
    }

    pub(crate) fn finish<E: From<&'static str>>(self) -> Result<String, E> {
        ensure(
            self.out.is_ascii(),
            "rendered frame must be strictly plain ASCII",
        )?;
        Ok(self.out)
    }
}

/// Shared scenario and live-market input parameterization for the cross-asset
/// (`Tab #154`) and frontier multi-asset (`Tab #155`) desks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CrossAssetDeskInputs {
    pub(crate) ref_date: Date,
    pub(crate) r_dom: f64,
    pub(crate) r_for: f64,
    pub(crate) slope: f64,
    pub(crate) eq_spot: f64,
    pub(crate) eq_vol: f64,
    pub(crate) fx_spot: f64,
    pub(crate) fx_vol: f64,
    pub(crate) credit_hazard: f64,
    pub(crate) infl_rate: f64,
    pub(crate) corr: f64,
    pub(crate) gas_level: f64,
    pub(crate) fast_mode: bool,
}

impl CrossAssetDeskInputs {
    pub(crate) fn from_scenario(ref_date: Date, scenario: ScenarioKind, fast_mode: bool) -> Self {
        let (
            r_dom,
            r_for,
            slope,
            eq_spot,
            eq_vol,
            fx_spot,
            fx_vol,
            credit_hazard,
            infl_rate,
            corr,
            gas_level,
        ) = match scenario {
            ScenarioKind::Normal => (
                0.042, 0.022, 0.006, 100.0, 0.20, 1.15, 0.12, 0.018, 0.024, 0.35, 3.20,
            ),
            ScenarioKind::RatesPlus50Bp => (
                0.047, 0.025, 0.006, 99.0, 0.21, 1.16, 0.125, 0.019, 0.026, 0.37, 3.25,
            ),
            ScenarioKind::CurveInversion => (
                0.052, 0.030, -0.008, 96.0, 0.23, 1.13, 0.135, 0.024, 0.021, 0.42, 3.05,
            ),
            ScenarioKind::EquityCrashMinus15Pct => (
                0.038, 0.020, 0.009, 85.0, 0.32, 1.09, 0.165, 0.030, 0.020, 0.60, 2.95,
            ),
            ScenarioKind::CreditWideningPlus100Bp => (
                0.041, 0.021, 0.007, 93.0, 0.26, 1.12, 0.145, 0.032, 0.023, 0.55, 3.10,
            ),
            ScenarioKind::StagflationPlus150Bp => (
                0.057, 0.031, 0.002, 90.0, 0.28, 1.18, 0.155, 0.027, 0.039, 0.50, 3.85,
            ),
        };
        Self {
            ref_date,
            r_dom,
            r_for,
            slope,
            eq_spot,
            eq_vol,
            fx_spot,
            fx_vol,
            credit_hazard,
            infl_rate,
            corr,
            gas_level,
            fast_mode,
        }
    }

    pub(crate) fn from_live_market(
        market: &MarketSnapshot,
        credit_bump: f64,
        rate_fallbacks: [f64; 4],
        clamp_slope_for_r_for: bool,
        fast_mode: bool,
    ) -> Self {
        let fc = finite_clamp;
        let ois0 = fc(market.ois_quotes[0], 0.005, 0.18, rate_fallbacks[0]);
        let ois1 = fc(market.ois_quotes[1], 0.005, 0.18, rate_fallbacks[1]);
        let ois2 = fc(market.ois_quotes[2], 0.005, 0.18, rate_fallbacks[2]);
        let fwd0 = fc(market.fwd_quotes[0], 0.005, 0.18, rate_fallbacks[3]);
        let r_dom = (0.45 * ois0 + 0.35 * ois1 + 0.20 * ois2).clamp(0.005, 0.18);
        let raw_slope = ois2 - ois0;
        let slope = raw_slope.clamp(-0.04, 0.04);
        let basis = (fwd0 - ois0).clamp(-0.02, 0.05);
        let r_for_slope = if clamp_slope_for_r_for {
            slope
        } else {
            raw_slope
        };
        let r_for = (0.60 * r_dom + 0.35 * r_for_slope - 0.25 * basis).clamp(0.003, 0.15);
        let eq_spot = fc(market.eq_spot, 20.0, 5_000.0, 100.0);
        let eq_vol_spot = fc(market.eq_vol, 0.06, 0.80, 0.20);
        let heston_vol = fc(
            market.heston_params.v0,
            1e-4,
            0.64,
            eq_vol_spot * eq_vol_spot,
        )
        .sqrt();
        let eq_vol = (0.5 * eq_vol_spot + 0.5 * heston_vol).clamp(0.06, 0.80);
        let cb = fc(credit_bump, -0.010, 0.15, 0.0);
        let infl_rate = market
            .inflation_quotes
            .first()
            .map_or(0.024, |&(_, q)| fc(q, 0.004, 0.10, 0.024));
        let corr = (0.35 + 1.2 * (eq_vol - 0.20) + 4.0 * cb.max(0.0)).clamp(0.15, 0.72);
        Self {
            ref_date: market.ref_date,
            r_dom,
            r_for,
            slope,
            eq_spot,
            eq_vol,
            fx_spot: (1.15 + 0.001 * (eq_spot - 100.0)).clamp(0.6, 2.2),
            fx_vol: (0.12 + 0.15 * (eq_vol - 0.20) + 0.30 * cb.max(0.0)).clamp(0.05, 0.45),
            credit_hazard: (0.018 + cb).clamp(0.003, 0.18),
            infl_rate,
            corr,
            gas_level: (3.20 * (1.0 + 8.0 * (infl_rate - 0.024))).clamp(1.5, 8.0),
            fast_mode,
        }
    }
}
