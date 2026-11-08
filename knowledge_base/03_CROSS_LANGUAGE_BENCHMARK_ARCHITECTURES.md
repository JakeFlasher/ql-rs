# Cross-language architecture patterns

These are design comparisons, not measured cross-language benchmarks. Scope is
limited to the inspected revisions linked below; ownership and concurrency
properties depend on the API and configuration, not just the language.

## Resolved trades and immutable market inputs

[Strata `171b1c3c`](https://github.com/OpenGamma/Strata/tree/171b1c3c9347e36534f014779064b1ff1bc19216) separates contractual products from resolved products and
pricing functions. Resolution fixes schedules and reference-data conventions
before repeated valuation. Scenario market-data containers distinguish common
values from scenario-varying values. This motivates the ql-rs separation of
trade specifications, resolved cashflows, market snapshots and numerical kernels.
It does not imply that every object in either project is immutable.

## Exposure cubes and counterparty analytics

[ORE `3d75a690`](https://github.com/OpenSourceRisk/Engine/tree/3d75a69087911a7e2cf1e6882da7bc27135c0762) provides a portfolio/exposure architecture around pricing
models, simulation scenarios, netting sets and collateral. A cube indexed by
netting set, date and path separates simulation from exposure and XVA reduction.
That separation also matters in ql-rs: collateral timing and unpaid cashflows
must be represented explicitly before aggregating CVA, DVA, funding or margin.
A similar container layout is not numerical equivalence between engines.

## Calibration sensitivities and tapes

[rateslib `1c4e6f06`](https://github.com/attack68/rateslib/tree/1c4e6f060e1b251f166221a03323336c295ba68a) illustrates curve-calibration Jacobians and shared
forward-AD variable structure. [CompFinance `6538e90c`](https://github.com/asavine/CompFinance/tree/6538e90c95993eebac6b728f1bf28b877bec9b5d) illustrates reverse
tape allocation and checkpointing. The useful distinction is between the
converged calibration equation and the solver's iteration trace: IFT can avoid
taping iterations when the root is regular and sensitivity conventions are known.

[Scripting `2eb71652`](https://github.com/asavine/Scripting/tree/2eb716521d6f9907792c88dfbdbcdc1137083fc0) illustrates compiling contract expressions to a
compact evaluation representation, including smoothing of payoff discontinuities.
ql-rs uses flat opcodes and scalar-generic execution. Smoothing introduces bias;
changing the smoothing width or observation grid changes the modeled payoff.

## Trade-offs

Resolved arrays reduce repeated date work but require careful lowering. Caches
avoid work only when dependencies and invalidation are correct. Reverse tapes
exchange recomputation for memory; checkpointing trades some of that memory back
for recomputation. SIMD helps independent work with compatible control flow but
does not guarantee full vector utilization. None of these choices establishes
zero overhead, a fixed optimal thread count, or superior financial coverage.
