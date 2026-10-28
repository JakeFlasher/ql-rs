# API Failure Contracts

Service integrations should use strict, fallible boundaries. Compatibility
wrappers remain available for notebooks and the terminal demo, but they may
panic or use best-effort fallbacks by design.

| Boundary | Strict API | Compatibility behavior |
|---|---|---|
| Curve calibration | `ql_portfolio::try_build_curve_system_typed` (or the `String` adapter `try_build_curve_system`) | `build_curve_system` panics on calibration failure. |
| Market context | `MarketSnapshot::try_to_market_context_typed` (or the `String` adapter `try_to_market_context`) | `to_market_context` falls back to exponential curves for UI continuity. |
| Portfolio valuation | `PortfolioDag::try_evaluate_portfolio_typed` | `try_evaluate_portfolio` converts typed failures to `String`; `evaluate_portfolio` panics on failure. |
| Audit-grade portfolio check | `try_evaluate_portfolio_uncached_typed` (or the `String` adapter `try_evaluate_portfolio_uncached`) | Incremental cached evaluation remains the fast default. |
| Script compilation | `BytecodeProgram::try_compile` / `validate` | `compile` preserves the low-friction AST-to-bytecode API; malformed programs must be validated before evaluation. |
| AD lane seeding | `Dual::try_variable`, `Dual2::try_variable` | Legacy `variable` constructors preserve fixed-kernel compatibility behavior. |

## Integration rule

Production/service code should propagate strict errors (`?`) and attach context
at the orchestration boundary. UI/demo code may use compatibility wrappers, but
must label fallback values and must not treat a successful render as proof that
market calibration succeeded.

Crate-local typed errors are preferred over a workspace-wide error enum: this
keeps dependencies and hot-path representations small while allowing callers
to match operational failures. Financial algorithms and model implementations
are unaffected by these contracts.

| Curve/interpolator node construction | `ql_curves::{DiscountCurve, ZeroCurve, MonotoneCubicZeroCurve}::try_new` and `ql_math::*Interpolator::try_new` | Legacy `new` constructors preserve infallible notebook ergonomics and panic on malformed node vectors. |

| Reverse-mode tape gradient | `ql_ad::TapeScope::try_gradient_from` / `ql_ad::try_gradient_from` | `gradient_from` retains the legacy panic contract when no tape is active. |

| Script validation | `BytecodeProgram::try_compile_typed` / `validate_typed` | `try_compile` / `validate` retain the legacy textual error adapter. |
| DML matrix/risk services | `ql_dml::*_typed` Cholesky, CEGA, and basket-risk adapters | Existing `String` results remain compatibility APIs. |
| Exotic autocallable services | `price_worst_of_autocallable_typed` / `_aad_typed` | Existing autocallable pricing functions retain textual errors. |
| Commodity calibration | `CommodityFuturesCurve::new_typed`, `CalibratedSchwartzSmith2F::calibrate_typed` | Existing constructors/calibrators retain textual errors. |
| Rates calibration | `CalibratedCapletVolCurve::bootstrap_bachelier_typed`, `calibrate_cheyette_coterminal_ad_typed` | Existing calibration functions retain textual errors. |
| Fixed-income/option solves | `cat_bond_z_spread_typed`, `american_implied_vol_typed` | Legacy `String` adapters preserve source compatibility. |
