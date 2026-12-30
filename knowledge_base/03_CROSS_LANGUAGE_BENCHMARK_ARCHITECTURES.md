# Cross-language architecture patterns

These comparisons follow the linked source revisions. The
[benchmark protocol](07_BENCHMARK_METHODOLOGY_AND_STUDY.md) measures pairs
of Rust implementations within this workspace.

## Resolve the contract once

In [Strata's `Swap.resolve`](https://github.com/OpenGamma/Strata/blob/171b1c3c9347e36534f014779064b1ff1bc19216/modules/product/src/main/java/com/opengamma/strata/product/swap/Swap.java#L350-L363),
each leg resolves against the same reference data. The result retains its
currencies and indices. In [ql-rs](../crates/ql-instruments/src/swap.rs),
a change of calendar or convention requires new schedules. For a change
of market rates alone, the dated legs can be reused with a new market.
Precomputed times also depend on the date from which they were measured.

## Track the claim between observation and payment

[ORE's `NPVCube`](https://github.com/OpenSourceRisk/Engine/blob/3d75a69087911a7e2cf1e6882da7bc27135c0762/OREAnalytics/orea/cube/npvcube.hpp#L38-L110)
indexes an identifier, date, sample and depth, with separate initial values.
An identifier can refer to an individual trade. In ql-rs,
[`NpvCube`](../crates/ql-xva/src/cube.rs) indexes netting set, time and path.
Check which claims have been aggregated before comparing exposure profiles.

[ORE's payment handler](https://github.com/OpenSourceRisk/Engine/blob/9453346261be64ca8cc9348f28b0a7d908bbeef7/OREData/ored/scripting/scriptengine.cpp#L733-L747)
checks that observation precedes or coincides with payment. The
[CAM cube tests](../crates/ql-xva/tests/cam_amc_cube_xva.rs) cover deferred
payments and autocalls. Fixing an amount resolves uncertainty in the amount.
The cash can still be outstanding on subsequent exposure dates.

## Distinguish the two calibration Jacobians

[rateslib](https://github.com/attack68/rateslib/blob/1c4e6f060e1b251f166221a03323336c295ba68a/python/rateslib/solver.py#L113-L126)
stores the derivative of instrument rate `j` with respect to variable `i` at
`J[i,j]`. It also exposes the [reverse mapping](https://github.com/attack68/rateslib/blob/1c4e6f060e1b251f166221a03323336c295ba68a/python/rateslib/solver.py#L180-L199)
needed to express parameter risk in quotes. Check the orientation, calibration
equation and quote units before comparing this matrix with ql-rs
[`try_jacobian_dtheta_dq`](../crates/ql-curves/src/multicurve_system.rs).
A futures price of `100 × (1 − r)` introduces both a sign and a scale change.

## Scope the reverse sweep

[CompFinance's `AADTape`](https://github.com/asavine/CompFinance/blob/6538e90c95993eebac6b728f1bf28b877bec9b5d/AADTape.h#L109-L156)
marks the nodes, derivative data and argument pointers together. In ql-rs
[`TapeScope`](../crates/ql-ad/src/tape/arena_core.rs) lets a trial valuation
discard its records while keeping the caller's prefix. Only return values
that remain valid after the trial records are gone.

[Savine's Scripting](https://github.com/asavine/Scripting/tree/2eb716521d6f9907792c88dfbdbcdc1137083fc0)
illustrates compilation and smoothing of payoff expressions. ql-rs has both
a generic path evaluator and a register program. At a discontinuity, compare
them at the same observation dates, smoothing width and branch convention.
A change of width can move the price even if both derivatives are correct.
