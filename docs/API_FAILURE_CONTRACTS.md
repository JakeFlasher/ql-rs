# API Failure Contracts

Service integrations should use strict, fallible boundaries. Compatibility
wrappers remain available for notebooks and the terminal demo, but they may
panic or use best-effort fallbacks by design.

| Boundary | Strict API | Compatibility behavior |
|---|---|---|
| Curve calibration | `ql_portfolio::try_build_curve_system_typed` (or the `String` adapter `try_build_curve_system`) | `build_curve_system` panics on calibration failure. |
| Market context | `MarketSnapshot::try_to_market_context_typed` (or the `String` adapter `try_to_market_context`) | `to_market_context` falls back to exponential curves for UI continuity. |
| Portfolio valuation | `PortfolioDag::try_evaluate_portfolio_typed` | `try_evaluate_portfolio` converts typed failures to `String`; `evaluate_portfolio` panics on failure. |
| Uncached portfolio valuation | `try_evaluate_portfolio_uncached_typed` (or the `String` adapter `try_evaluate_portfolio_uncached`) | Incremental cached evaluation remains the fast default. |
| Script compilation/evaluation | `BytecodeProgram::try_compile` / `validate` / `try_eval_path` | `compile` and `eval_path` preserve low-friction/performance APIs; malformed programs must be validated before evaluation. |
| AD lane seeding | `Dual::try_variable`, `Dual2::try_variable` | Legacy `variable` constructors preserve fixed-kernel compatibility behavior. |
| Empty smooth reductions | `ql_ad::try_smooth_min_slice` (service validation) | `smooth_min_slice` retains its explicit non-empty-input panic contract. |
| Curve/interpolator node construction | `ql_curves::{DiscountCurve, ZeroCurve, MonotoneCubicZeroCurve}::try_new` and `ql_math::*Interpolator::try_new` | Legacy `new` constructors preserve infallible notebook ergonomics and panic on malformed node vectors. |
| Hagan--West bootstrap | `ql_curves::try_bootstrap_hagan_west_monotone_convex_curve` | `bootstrap_hagan_west_monotone_convex_curve` retains the compatibility panic contract for malformed pillar input. |
| Reverse-mode tape gradient | `ql_ad::TapeScope::try_gradient_from` / `ql_ad::try_gradient_from` | `gradient_from` retains the legacy panic contract when no tape is active. |
| Script validation | `BytecodeProgram::try_compile_typed` / `validate_typed` | `try_compile` / `validate` retain the legacy textual error adapter. |
| DML matrix/risk services | `ql_dml::*_typed` Cholesky, CEGA, and basket-risk adapters | Existing `String` results remain compatibility APIs. |
| Exotic autocallable services | `price_worst_of_autocallable_typed` / `_aad_typed` | Existing autocallable pricing functions retain textual errors. |
| Commodity calibration | `CommodityFuturesCurve::new_typed`, `CalibratedSchwartzSmith2F::calibrate_typed` | Existing constructors/calibrators retain textual errors. |
| Rates calibration | `CalibratedCapletVolCurve::bootstrap_bachelier_typed`, `calibrate_cheyette_coterminal_ad_typed` | Existing calibration functions retain textual errors. |
| Fixed-income/option solves | `cat_bond_z_spread_typed`, `american_implied_vol_typed` | Legacy `String` adapters preserve source compatibility. |
| Catastrophe bond construction/valuation | `ql_fixed_income::CatBond::{try_new, try_price_analytical, try_price_mc}` (`CatBondSpec`) | `new`, `price_analytical`, and `price_mc` panic on invalid schedule/peril inputs or non-finite valuations. |
| Rough-volatility surrogate calibration | `ql_models::try_evaluate_jacquier_chebyshev_rough_vol_surrogate` | `evaluate_jacquier_chebyshev_rough_vol_surrogate` uses a damped pseudoinverse fallback on singular smile Jacobians and panics on invalid inputs. |
| Regulatory capital (`SA-CCR`, `SA-CVA`, `FRTB-SbM`, `FRTB-DRC`, `QCCP`) | `ql_xva::{try_evaluate_sa_ccr_capital, try_evaluate_sa_cva, try_compute_frtb_sbm, effective_drc_risk_weight, try_compute_frtb_drc, try_compute_qccp, try_compute_frtb_sbm_qccp, try_compute_frtb_sa_complete}` | Strict-only typed error boundaries (`*_v15..*_v17` compatibility aliases retained); `try_evaluate_sa_cva` clears workspace diagnostics on failure. |
| QCCP clearing & FRTB BnB preparation | `ql_portfolio::{prepare_qccp_clearing_frtb_bnb, prepare_frtb_drc_clearing_bnb}` | Strict-only typed validation (`QccpClearingFrtbBnbError` / `FrtbDrcClearingBnbError`; `prepare_qccp_clearing_frtb_bnb_v17` and `QccpClearingFrtbBnbErrorV17` compatibility aliases retained) of DRC positions, seniority hedge overlays, obligor rating consistency, quotes, axes, capital caps, and cardinality before grid search. |
| Chinese convertible bond valuation | `ccb::try_price_cb` | Strict-only typed validation (`CbPricingError`) of market alignment, immediate-conversion eligibility, and finite outputs. |

## Integration rule

Production/service code should propagate strict errors (`?`) and attach context
at the orchestration boundary. UI/demo code may use compatibility wrappers, but
must label fallback values and must not treat a successful render as proof that
market calibration succeeded.

Crate-local typed errors are preferred over a workspace-wide error enum: this
keeps dependencies and hot-path representations small while allowing callers
to match operational failures.
