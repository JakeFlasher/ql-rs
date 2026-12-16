//! Shared formatting, table-box, and market-input clamp helpers for workstation telemetry.

use crate::canvas::pad_visible;
use crate::{DeskWorkstation, MarketSnapshot, render_diverging_bar};
use std::fmt::Write;

#[inline]
pub(super) fn first_inflation_or(m: &MarketSnapshot, default: f64) -> f64 {
    m.inflation_quotes
        .first()
        .map(|(_, v)| *v)
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

#[inline]
pub(super) fn bumped_ois_or(m: &MarketSnapshot, credit_bump: f64, default: f64) -> f64 {
    m.ois_quotes
        .first()
        .copied()
        .filter(|v| v.is_finite())
        .unwrap_or(default)
        + credit_bump
}

#[inline]
pub(super) fn inflation_adjusted_ois_rate(m: &MarketSnapshot, credit_bump: f64) -> (f64, f64) {
    let inflation = first_inflation_or(m, 0.02);
    let r = bumped_ois_or(m, credit_bump, 0.03) + inflation * 0.05;
    (inflation, r)
}

#[inline]
pub(super) fn clamped_spot(m: &MarketSnapshot, floor: f64) -> f64 {
    if m.eq_spot.is_finite() {
        m.eq_spot.max(floor)
    } else {
        100.0_f64.max(floor)
    }
}

#[inline]
pub(super) fn credit_scaled_vol(m: &MarketSnapshot, credit_bump: f64, floor: f64) -> f64 {
    let vol = if m.eq_vol.is_finite() {
        m.eq_vol.max(floor)
    } else {
        0.2_f64.max(floor)
    };
    vol * (1.0 + credit_bump * 2.0)
}

pub(super) fn max_abs_bucket(buckets: &[(String, f64)]) -> f64 {
    buckets
        .iter()
        .map(|x| x.1.abs())
        .fold(0.0, f64::max)
        .max(1.0)
}

pub(super) fn format_ladder_row(
    prefix: &str,
    label: &str,
    value: f64,
    max_abs: f64,
    ansi_color: bool,
) -> String {
    format!(
        "{prefix} {label:>3}: {value:>9.2} {}",
        render_diverging_bar(value, max_abs, 10, ansi_color)
    )
}

pub(super) fn format_optional_metric(value: Option<f64>, precision: usize) -> String {
    value.map_or_else(|| "unavailable".to_string(), |v| format!("{v:.precision$}"))
}

pub(super) fn write_boxed_row(
    out: &mut String,
    left: &str,
    right: &str,
    left_width: usize,
    right_width: usize,
) {
    let _ = writeln!(
        out,
        "│{}│{}│",
        pad_visible(left, left_width),
        pad_visible(right, right_width)
    );
}

impl DeskWorkstation {
    #[inline]
    pub(super) fn eval_live_metric(&self, f: fn(&MarketSnapshot, f64) -> f64) -> f64 {
        f(&self.scenario_market(), self.scenario_credit_bump())
    }
}

macro_rules! delegate_live_metrics {
    ($($method:ident => $from_market:ident),* $(,)?) => {
        impl DeskWorkstation {
            $(
                pub fn $method(&self) -> f64 {
                    self.eval_live_metric(Self::$from_market)
                }
            )*
        }
    };
}

pub(super) use delegate_live_metrics;
