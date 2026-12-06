//! Market-maker quote obligations, DMA price-cage latency, intraday order-book execution, margin/lending rules, bondholder governance, Campisi Greeks, and odd-lot conversion.

mod governance_compliance;
mod intraday_order_book;
mod margin_lending_hedging;
mod market_making_arbitrage;
mod speculative_float_sentiment;

pub use governance_compliance::*;
pub use intraday_order_book::*;
pub use margin_lending_hedging::*;
pub use market_making_arbitrage::*;
pub use speculative_float_sentiment::*;
