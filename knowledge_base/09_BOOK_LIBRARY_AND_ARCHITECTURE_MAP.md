# Domain bibliography

Use these books for background. The [paper references](06_LITERATURE_AND_REFERENCES.md)
and [model assumptions](../docs/ANALYTICAL_APPROXIMATIONS.md) identify the
equations, conventions and restrictions used by particular calculations.

| Domain | Books and authors | Topics |
|---|---|---|
| quantitative methods | Hastie–Tibshirani–Friedman (2009) *ESL II*; Tsay (2010) *Analysis of Financial Time Series*; Tsay (2014) *Multivariate Time Series Analysis*; Greene (2019); Wooldridge (2023) | GARCH / EGARCH / GJR-GARCH, Heston–Nandi GARCH option pricing, DCC-GARCH, BEKK-GARCH, state-space Kalman filtering, Johansen cointegration |
| economics | Cochrane (2023) *Fiscal Theory of the Price Level*; Mas-Colell–Whinston–Green (1995); Romer (2019); Hart & Mas-Colell (2000) | Campbell–Shiller fiscal valuation identity, Arrow–Debreu state prices, regret-matching equilibria |
| financial reporting analysis | Penman (2013) *Financial Statement Analysis and Security Valuation*; Kieso et al. (2020) *IFRS*; HKFRS 9 (2024) / IAS 32 | Residual Income (`RIV`), Abnormal Earnings Growth (`AEG`), IFRS 9 Stage 1/2/3 Expected Credit Loss (`ECL`), bifurcated convertibles |
| equity | Damodaran (2025) *Investment Valuation* (4th ed.) | Multi-stage FCFF/FCFE/DDM, Implied Equity Risk Premium (`IERP`) via 1D IFT, real options |
| fixed income and credit | Brigo & Mercurio (2006) *Interest Rate Models*; Crépey–Bielecki–Brigo (2014) *Counterparty Risk and Funding*; Tuckman & Serrat (2011); Veronesi (2010); Davidson & Levin (2014) *Mortgage Valuation Models*; Duffie & Singleton (2003) *Credit Risk* | LMM/SMM swaption approximations, Fong–Vasicek stochastic-vol short rate, Marshall–Olkin common-shock XVA, 4-factor mortgage prepayment & IO/PO strip OAS, Duffie–Singleton `RMV` vs. `RFV` credit basis |
| portfolio management and asset pricing | Cochrane (2005) *Asset Pricing*; Pedersen (2015) *Efficiently Inefficient* | Hansen–Jagannathan SDF bounds, Garleanu–Pedersen (2013) dynamic multi-period portfolio optimization with quadratic transaction costs & alpha decay |
| behavioral finance | Wakker (2010) *Prospect Theory*; Barberis–Jin–Wang (2021); Shleifer (2000); Hommes & LeBaron (2018) | Cumulative Prospect Theory (`CPT`) Prelec probability weighting, DSSW noise-trader limits to arbitrage |
| risk management | McNeil–Frey–Embrechts (2015) *Quantitative Risk Management*; Embrechts–Klüppelberg–Mikosch (1997); Föllmer & Schied (2025) *Stochastic Finance*; Potters & Bouchaud (2020) *Random Matrix Theory*; Gregory (2020) *The xVA Challenge*; Christoffersen (2012); Sornette (2017) | Peaks-Over-Threshold (`POT`) Generalized Pareto Distribution (`GPD`) extreme VaR/ES, Rotationally Invariant Estimators (`RIE`), spectral risk measures, Kupiec/Christoffersen backtesting, JLS LPPL crash hazard |
| microstructure and trading | Cartea–Jaimungal–Penalva (2015) *Algorithmic and High-Frequency Trading*; Foucault–Pagano–Röell (2013) *Market Liquidity*; Hasbrouck (2007); O'Hara (1995); Harris (2003) | GLFT infinite-horizon inventory market making, optimal execution with order-flow alpha, Kyle (1985) $\lambda$, Glosten–Milgrom (1985) adverse selection, EKOP `PIN`, Hasbrouck information share |
| performance and attribution | Bacon (2023) *Practical Portfolio Performance Measurement and Attribution*; Bacon (2022) *Risk-Adjusted Performance*; Christopherson–Carino–Ferson (2009); Colin (2016) | Brinson–Hood–Beebower (`BHB`) & Brinson–Fachler (`BF`) attribution, Carino (1999) & Menchero multi-period geometric smoothing, Karnosky–Singer multi-currency attribution, Campisi fixed-income attribution |
| fund level arbitrage | Madhavan (2016) *ETFs*; Hill et al. (2025); Abner (2016); van der Merwe (2015) | ETF creation/redemption AP custom-basket no-arbitrage bands, Bangia exogenous Liquidity-Adjusted VaR (`LVaR`) |
| Convertible bonds and shared foundations | De Spiegeleer–Schoutens–Van Hulle (2014) *The Handbook of Hybrid Securities*; Calamos (2003); Koziol (2004); Thorp & Kassouf (1967); Glasserman (2003); Lando (2004); Hull (2022) | Mandatory Convertibles (`DECS` / `PERCS` / `PRIDES`), endogenous warrant dilution, make-whole & soft-call Parisian triggers, Malliavin/LRM Monte Carlo Greeks |
| Signatures and structural finance | Bayer–dos Reis–Horvath–Oberhauser (2025) *Signature Methods in Finance* (Springer OA); Sîrbu–Pikovsky–Shreve (2004) *Perpetual Convertible Bonds*; FEDS (2024) *Optimal Design of Contingent Capital*; López de Prado (2025) *Causality in Factor Investing* | Truncated path signatures $\mathrm{Sig}^N(X)$ & Chen's identity, structural firm-value Dynkin game convertible bonds, dual-trigger AT1 CoCos |

---

## Implementation pointers

- Follow [dated cashflows and portfolio risk](05_BLUEPRINT_MODERN_RUST_QUANTLIB.md)
  from schedule construction through calibration and sensitivity aggregation.
- Check [prices, dates and exercise](08_MODEL_VALIDATION.md#prices-dates-and-exercise)
  for convertible payment, exercise, dilution and recovery examples.
- For risk reports, start with the [capital and collateral](08_MODEL_VALIDATION.md#capital-and-collateral)
  and [statistical diagnostics](08_MODEL_VALIDATION.md#statistical-diagnostics)
  examples. The [failure contracts](../docs/API_FAILURE_CONTRACTS.md) describe
  how the public entry points handle missing or invalid inputs.
