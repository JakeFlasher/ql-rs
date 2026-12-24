//! Modularized `DeskWorkstation` live telemetry, chart rendering, and dashboard layout.
//!
//! `DeskWorkstation` telemetry methods are partitioned across coherent domain
//! submodules while sharing formatting, box-drawing, and market-clamp helpers:
//!
//! - `helpers`: shared market-quote clamping, bucket scaling, diverging-bar ladder
//!   row formatting, optional-metric display, box-row layout, and `eval_live_metric`.
//! - `rates_credit`: multi-curve OIS/SOFR/IBOR basis, special repo, interbank
//!   liquidity, callable/MBS/CMO fixed-income, and CDS/CDO credit telemetry.
//! - `vol_exotics`: rough/local/stochastic volatility (SABR/ZABR/SVI/Bergomi/Heston),
//!   smile asymptotics, variance/corridor swaps, implied trees, and hybrid exotics.
//! - `commodities_fx_inflation`: CPI/TIPS/YoY inflation seasonality, cross-currency
//!   and quanto FX smiles, TARF/PRDC/KIKO structures, and energy/commodity spreads.
//! - `macro_econometrics`: monetary-policy rules, FOMC path/announcement factors,
//!   survey expectations, and affine/VARMA/Kalman/VECM term-structure econometrics.
//! - `portfolio_xva`: portfolio allocation, LOB/market-making execution, XVA/ColVA
//!   and IRRBB telemetry.
//! - `frame_and_dashboard`: `step_tick` frame assembly, Braille charts, and dashboard
//!   frame rendering.

mod commodities_fx_inflation;
mod frame_and_dashboard;
mod helpers;
mod macro_econometrics;
mod portfolio_xva;
mod rates_credit;
mod vol_exotics;
