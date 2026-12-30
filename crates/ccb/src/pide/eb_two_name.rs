use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbNameState {
    BothAlive,
    IssuerDefaulted,
    UnderlyingDefaulted,
    BothDefaulted,
}

#[derive(Clone, Debug)]
pub struct EbMarkedIntensityCurve {
    // Segment k covers (end_times[k-1], end_times[k]], starting at 0.
    // Last segment extrapolates flat. Annual continuous intensities.
    pub end_times: Vec<f64>,
    pub issuer_only: Vec<f64>,
    pub underlying_only: Vec<f64>,
    pub common: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
pub enum EbLiveDefaultSettlement {
    CashFractionOfPrincipal {
        recovery: f64,
    },
    PostDefaultShares {
        fraction_of_conversion_shares: f64,
    },
    GreaterOfCashAndShares {
        cash_recovery: f64,
        fraction_of_conversion_shares: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum EbPendingIssuerDefault {
    CashFractionOfFrozenElectionValue { recovery: f64 },
    // Shares continue to contractual delivery; fixed cash is closed out now.
    SegregatedShares { fixed_cash_recovery: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct EbTwoNameDeliveryPolicy {
    pub issuer_default: EbPendingIssuerDefault,
    pub dividend_entitlement: PendingDividendEntitlement,
    pub adjust_elected_shares_for_corporate_actions: bool,
}

#[derive(Clone, Debug)]
pub struct EbTwoNameJumpModel {
    pub intensities: EbMarkedIntensityCurve,
    // S jumps to (1-loss)*S at issuer-only default; common/underlying default
    // wipe the underlying to zero. No second issuer-only jump after default.
    pub issuer_only_stock_loss: f64,
    pub nondefault_jumps: Option<CcbJumpModel>,
    pub live_default: EbLiveDefaultSettlement,
}

#[derive(Clone, Debug)]
pub struct EbTwoNamePideConfig {
    pub spot_nodes: usize,
    pub log_half_width: f64,
    pub time_steps_per_year: usize,
    pub jump_nodes: usize,
    pub jump_tail_tolerance: f64,
    pub poisson_tail_tolerance: f64,
    pub max_uniformization_terms: usize,
    pub max_legal_states: usize,
    pub max_working_cells: usize,
    pub max_transport_work: usize,
    pub smoothing_width: f64,
    pub validate_refinement: bool,
}

#[derive(Clone, Copy)]
pub enum EbTwoNameClaim<'a> {
    LiveConvertible,
    FrozenDelivery {
        delivery: &'a ResolvedConversionDelivery,
        state: EbNameState,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTwoNameRiskParameter {
    Spot,
    FlatVolatility,
    ParallelRate,
    Carry,
    IssuerIntensityPillar(usize),
    UnderlyingIntensityPillar(usize),
    CommonIntensityPillar(usize),
    IssuerOnlyStockLoss,
    LiveCashRecovery,
    PendingCashRecovery,
    LiquidityOas,
    PendingBorrow,
    JumpIntensity,
    MertonMean,
    MertonStdDev,
    KouUpProbability,
    KouUpDecay,
    KouDownDecay,
}

pub struct EbTwoNameTangentRequest<'a> {
    pub parameters: &'a [EbTwoNameRiskParameter],
}

#[derive(Clone, Debug)]
pub struct EbTwoNameSensitivity {
    pub parameter: EbTwoNameRiskParameter,
    pub price: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}

#[derive(Clone, Debug)]
pub struct EbTwoNameDeliveryReport {
    pub dirty_value: f64,
    pub cash_component: f64,
    pub sensitivities: Vec<EbTwoNameSensitivity>,
    pub legal_states: usize,
    pub pending_cohorts: usize,
    pub transport_steps: usize,
    pub max_martingale_residual: f64,
    /// Sum of local primal/tangent Poisson remainder bounds, before legal composition.
    pub uniformization_tail_bound: f64,
    pub peak_working_cells: usize,
    pub refinement_price_change: Option<f64>,
}

impl Default for EbTwoNamePideConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 81,
            log_half_width: 2.0,
            time_steps_per_year: 160,
            jump_nodes: 41,
            jump_tail_tolerance: 1e-9,
            poisson_tail_tolerance: 1e-12,
            max_uniformization_terms: 512,
            max_legal_states: 64,
            max_working_cells: 20_000_000,
            max_transport_work: 500_000_000,
            smoothing_width: 0.0,
            validate_refinement: false,
        }
    }
}
impl EbMarkedIntensityCurve {
    pub(super) fn validate_directions(
        &self,
        risk: &[EbTwoNameRiskParameter],
    ) -> Result<(), CbPricingError> {
        use EbTwoNameRiskParameter::*;
        let len = self.end_times.len();
        if len == 0
            || self.end_times.iter().any(|t| !positive(*t))
            || self.end_times.windows(2).any(|w| w[0] >= w[1])
            || [&self.issuer_only, &self.underlying_only, &self.common]
                .iter()
                .any(|v| v.len() != len || v.iter().any(|x| !nonnegative(*x)))
        {
            return Err(invalid("invalid EB marked intensity curve"));
        }
        if risk.len() > 32 || risk.iter().enumerate().any(|(i, p)| risk[..i].contains(p)) {
            return Err(invalid("duplicate or excessive EB tangent lanes"));
        }
        if risk.iter().any(|p| matches!(p, IssuerIntensityPillar(k) | UnderlyingIntensityPillar(k) | CommonIntensityPillar(k) if *k >= len)) {
            return Err(invalid("EB intensity direction out of range"));
        }
        Ok(())
    }

    pub(super) fn at_end(&self, end: f64, risk: &[EbTwoNameRiskParameter]) -> [JumpJet; 3] {
        use EbTwoNameRiskParameter::*;
        // All clocks split at curve knots. The midpoint can round onto the previous pillar.
        let k = self
            .end_times
            .partition_point(|t| *t < end)
            .min(self.end_times.len() - 1);
        [
            eb_seed(self.issuer_only[k], IssuerIntensityPillar(k), risk),
            eb_seed(self.underlying_only[k], UnderlyingIntensityPillar(k), risk),
            eb_seed(self.common[k], CommonIntensityPillar(k), risk),
        ]
    }
}

pub(super) fn eb_seed(
    val: f64,
    p: EbTwoNameRiskParameter,
    risk: &[EbTwoNameRiskParameter],
) -> JumpJet {
    JumpJet {
        val,
        d: std::array::from_fn(|j| f64::from(risk.get(j) == Some(&p))),
    }
}

pub(super) fn checked_eb_value(x: JumpJet) -> Result<JumpJet, CbPricingError> {
    if x.val.is_finite() && x.d.iter().all(|d| d.is_finite()) {
        Ok(x)
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

impl EbTwoNamePideConfig {
    pub(super) fn clock(&self, left: f64, right: f64) -> Result<Vec<f64>, CbPricingError> {
        let count = ((right - left) * self.time_steps_per_year as f64)
            .ceil()
            .max(1.0) as usize;
        if count > self.max_transport_work {
            return Err(limit("EB time budget"));
        }
        crate::afv::uniform_pde_times(left, right, count, 1, self.max_working_cells)
    }

    pub(super) fn validate_grid(&self) -> Result<(), CbPricingError> {
        if self.max_legal_states < 4
            || self.spot_nodes < 3
            || !positive(self.log_half_width)
            || self.time_steps_per_year == 0
            || !positive(self.poisson_tail_tolerance)
            || self.poisson_tail_tolerance >= 1.0
            || self.max_uniformization_terms == 0
            || !nonnegative(self.smoothing_width)
        {
            return Err(invalid("invalid EB numerical controls"));
        }
        self.spot_nodes
            .checked_add(1)
            .and_then(|x| x.checked_mul(4 * 33 * 48))
            .and_then(|x| {
                self.jump_nodes
                    .checked_mul(33 * 6)
                    .and_then(|j| x.checked_add(j))
            })
            .filter(|x| *x <= self.max_working_cells)
            .ok_or_else(|| limit("EB preallocation name/tangent bound"))?;
        Ok(())
    }
}

impl EbTwoNameJumpModel {
    pub(super) fn jump_law(
        &self,
        cfg: &JumpAfvPideConfig,
        market: &ConvertibleMarketSnapshot,
        risk: &[EbTwoNameRiskParameter],
        geometry: Option<&EbPanelGeometry>,
    ) -> Result<JumpLaw, CbPricingError> {
        let jump = self.nondefault_jumps.unwrap_or(CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        });
        let mut law = JumpLaw::new(jump, cfg)?;
        law.geometry = geometry.map(|g| g.jumps.clone());
        let (lanes, params): (Vec<_>, Vec<_>) = risk
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                use EbTwoNameRiskParameter::*;
                Some((
                    i,
                    match p {
                        JumpIntensity => JumpRiskParameter::JumpIntensity,
                        MertonMean => JumpRiskParameter::MertonMean,
                        MertonStdDev => JumpRiskParameter::MertonStdDev,
                        KouUpProbability => JumpRiskParameter::KouUpProbability,
                        KouUpDecay => JumpRiskParameter::KouUpDecay,
                        KouDownDecay => JumpRiskParameter::KouDownDecay,
                        _ => return None,
                    },
                ))
            })
            .unzip();
        law.prepare_tangents(jump, cfg, market, &params)?;
        law.scatter_lanes(&lanes, risk.len());
        Ok(law)
    }
}

impl EbNameState {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::BothAlive => 0,
            Self::IssuerDefaulted => 1,
            Self::UnderlyingDefaulted => 2,
            Self::BothDefaulted => 3,
        }
    }
}
#[derive(Clone, Copy)]
pub(super) enum EbComponent {
    Live {
        principal: f64,
        ratio: f64,
        cash: bool,
    },
    Share,
    Cash,
    Recovery,
    Equity,
}
pub(super) struct EbBasis {
    pub(super) share: Vec<JumpJet>,
    pub(super) share_cash: Vec<JumpJet>,
    pub(super) cash: Vec<JumpJet>,
    pub(super) recovery: Vec<JumpJet>,
}
pub(super) struct EbAffineContinuation {
    pub(super) time: f64,
    pub(super) edges: [JumpJet; 8],
    pub(super) coefficients: [JumpJet; 8],
}
pub(super) struct EbContext<'a> {
    pub(super) contract: Option<&'a ResolvedConvertibleBond>,
    pub(super) market: &'a ConvertibleMarketSnapshot,
    pub(super) model: &'a EbTwoNameJumpModel,
    pub(super) policy: &'a EbTwoNameDeliveryPolicy,
    pub(super) spreads: DeliverySpreads,
    pub(super) numerics: &'a EbTwoNamePideConfig,
    pub(super) risk: &'a [EbTwoNameRiskParameter],
    pub(super) pledge: Option<&'a EbPledgeCloseoutTerms>,
    pub(super) pledge_risk: &'a [EbPledgeRiskParameter],
    // Invocation-local actual-share overrides for the finite collateral ledger.
    pub(super) collateral_shares: std::cell::Cell<Option<f64>>,
    pub(super) segregated_fraction: std::cell::Cell<Option<JumpJet>>,
    pub(super) geometry: Option<&'a EbPanelGeometry>,
    pub(super) rolling_law: Option<&'a JumpLaw>,
    pub(super) spots: Vec<f64>,
    pub(super) coordinates: Vec<JumpJet>,
    pub(super) left: std::cell::Cell<bool>,
    pub(super) exercise_ties: std::cell::Cell<[bool; 32]>,
    pub(super) jumps: Vec<(JumpJet, JumpJet)>,
    pub(super) jump_rate: JumpJet,
    pub(super) affine:
        std::cell::RefCell<std::collections::BTreeMap<(usize, usize), EbAffineContinuation>>,
    pub(super) work: std::cell::Cell<usize>,
    pub(super) steps: std::cell::Cell<usize>,
    pub(super) peak: std::cell::Cell<usize>,
    pub(super) tail: std::cell::Cell<f64>,
    pub(super) martingale: std::cell::Cell<f64>,
    pub(super) kinks: std::cell::Cell<[bool; 32]>,
    pub(super) cohorts: std::cell::Cell<usize>,
}
impl EbContext<'_> {
    pub(super) fn bond(&self) -> Result<&ResolvedConvertibleBond, CbPricingError> {
        self.contract
            .ok_or_else(|| invalid("EB delivery requires resolved bond terms"))
    }

    pub(super) fn seed(&self, x: f64, p: EbTwoNameRiskParameter) -> JumpJet {
        eb_seed(x, p, self.risk)
    }
    pub(super) fn slope_changed(
        &self,
        value: &JumpJet,
        shadow: &JumpJet,
        j: usize,
        input_spot: f64,
    ) -> bool {
        // Delta is measured in shares. Scaling it by the face amount can
        // hide the change from cash redemption to physical conversion.
        let unit = if self.risk.get(j) == Some(&EbTwoNameRiskParameter::Spot) && input_spot > 0.0 {
            value.val.abs() / input_spot
        } else {
            value.val.abs()
        };
        let norm = unit + value.d[j].abs().max(shadow.d[j].abs());
        (value.d[j] - shadow.d[j]).abs() > 1e-10 * norm
    }
    pub(super) fn pledge_seed(&self, x: f64, p: EbPledgeRiskParameter) -> JumpJet {
        JumpJet {
            val: x,
            d: std::array::from_fn(|i| {
                f64::from(
                    i >= self.risk.len()
                        && self.pledge_risk.get(i.wrapping_sub(self.risk.len())) == Some(&p),
                )
            }),
        }
    }
    pub(super) fn gamma(&self) -> JumpJet {
        if let Some(gamma) = self.segregated_fraction.get() {
            return gamma;
        }
        self.pledge.map_or(jc(1.0), |p| {
            self.pledge_seed(
                p.pending_segregated_fraction,
                EbPledgeRiskParameter::PendingSegregatedFraction,
            )
        })
    }
    pub(super) fn mark(&self, x: JumpJet) {
        let mut k = self.kinks.get();
        for j in 0..32 {
            k[j] |= x.d[j] != 0.0;
        }
        self.kinks.set(k);
    }
    pub(super) fn stock(&self, i: usize) -> JumpJet {
        self.coordinates[i]
    }
    pub(super) fn pending_policy(&self) -> ConversionDeliveryPolicy {
        ConversionDeliveryPolicy {
            dividend_entitlement: self.policy.dividend_entitlement,
            default_settlement: PendingDefaultSettlement::Zero,
            adjust_elected_shares_for_corporate_actions: self
                .policy
                .adjust_elected_shares_for_corporate_actions,
        }
    }
    pub(super) fn live_recovery(&self, recovery: f64) -> JumpJet {
        let r = self.seed(recovery, EbTwoNameRiskParameter::LiveCashRecovery);
        if let Some(contract) = self.rolling_law.and(self.contract) {
            let support = &contract.spec.spec.credit_support;
            let (effective, hit_kink) = crate::resolve::effective_recovery_rate_jet(
                r,
                support.secured || support.guarantor.is_some(),
                support.recovery_rate,
            );
            if hit_kink {
                self.mark(r);
            }
            effective * crate::resolve::default_cash_recovery_fraction(contract)
        } else {
            r
        }
    }
    fn pledge_terms(&self, p: &EbPledgeCloseoutTerms, ratio: f64) -> (JumpJet, JumpJet) {
        let EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } = self.model.live_default
        else {
            unreachable!()
        };
        let coverage = self.pledge_seed(p.live_coverage, EbPledgeRiskParameter::LiveCoverage);
        let haircut = self.pledge_seed(
            p.liquidation_haircut,
            EbPledgeRiskParameter::LiquidationHaircut,
        );
        let shares = self.collateral_shares.get().map_or(coverage * ratio, jc);
        (self.live_recovery(recovery), (jc(1.0) - haircut) * shares)
    }
    fn below_cap(&self, collateral: JumpJet, principal: f64, recovery: JumpJet) -> bool {
        if collateral.val == principal && principal > 0.0 && recovery.val < 1.0 {
            self.mark(collateral);
            self.left.get()
        } else {
            collateral.val < principal
        }
    }
    pub(super) fn closeout(
        &self,
        stock: JumpJet,
        principal: f64,
        ratio: f64,
        cash_only: bool,
        tail: bool,
    ) -> JumpJet {
        if let Some(p) = self.pledge {
            let (r, shares) = self.pledge_terms(p, ratio);
            let collateral = shares * stock;
            let capped = if self.below_cap(collateral, principal, r) {
                collateral
            } else {
                jc(principal)
            };
            return r * principal + (jc(1.0) - r) * capped;
        }
        let (recovery, fraction, greater) = match self.model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => (recovery, 0.0, false),
            EbLiveDefaultSettlement::PostDefaultShares {
                fraction_of_conversion_shares,
            } => (0.0, fraction_of_conversion_shares, false),
            EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery,
                fraction_of_conversion_shares,
            } => (cash_recovery, fraction_of_conversion_shares, true),
        };
        let cash = self.live_recovery(recovery) * principal;
        let shares = stock * (ratio * fraction);
        let use_shares = if tail {
            fraction * ratio > 0.0
        } else if greater {
            if cash.val == shares.val && jets_differ(cash, shares) {
                self.mark(cash - shares);
            }
            shares.val > cash.val || (shares.val == cash.val && self.left.get())
        } else {
            fraction > 0.0
        };
        if use_shares {
            if cash_only { jc(0.0) } else { shares }
        } else {
            cash
        }
    }
    /// Bounded affine continuation for default recovery above the finite
    /// stock grid.  If the principal cap lies above `S_max`, the [S_max,
    /// S_cap] segment is affine but the infinite tail is constant principal;
    /// extending the affine slope beyond the cap would violate recovery.
    pub(super) fn live_default_asymptote(
        &self,
        retention: JumpJet,
        principal: f64,
        ratio: f64,
        cash_only: bool,
    ) -> [JumpJet; 2] {
        if let Some(p) = self.pledge {
            let (recovery, shares) = self.pledge_terms(p, ratio);
            let retained = shares * retention;
            let base = recovery * principal;
            let top = self.stock(self.spots.len() - 1);
            let collateral = retained * top;
            if !self.below_cap(collateral, principal, recovery) {
                return [jc(0.0), jc(principal)];
            }
            let up = top - self.stock(self.spots.len() - 2);
            let mut reach = top + up;
            for (x, _) in &self.jumps {
                if (x.val * top.val) > reach.val {
                    reach = *x * top;
                }
            }
            let excess = (jc(1.0) - recovery) * collateral;
            // Keep the linear slope at zero coverage or full haircut.
            if self.below_cap(retained * reach, principal, recovery) {
                return [excess, base];
            }
            // Secant through the last node and the capped value at the
            // furthest reachable stock keeps the extrapolated recovery bounded.
            let r_top = base + excess;
            let a = (jc(1.0) - recovery) * (jc(principal) - collateral) / (reach - top) * top;
            return [a, r_top - a];
        }
        let (recovery, fraction, greater) = match self.model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => (recovery, 0.0, false),
            EbLiveDefaultSettlement::PostDefaultShares {
                fraction_of_conversion_shares,
            } => (0.0, fraction_of_conversion_shares, false),
            EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery,
                fraction_of_conversion_shares,
            } => (cash_recovery, fraction_of_conversion_shares, true),
        };
        let slope = retention * (ratio * fraction);
        if slope.val > 0.0 || !greater && fraction > 0.0 {
            [
                if cash_only {
                    jc(0.0)
                } else {
                    slope * self.stock(self.spots.len() - 1)
                },
                jc(0.0),
            ]
        } else {
            [jc(0.0), self.live_recovery(recovery) * principal]
        }
    }
    pub(super) fn interval(&self, x: JumpJet) -> usize {
        let n = self.spots.len();
        let hi = self.spots.partition_point(|s| *s < x.val).clamp(1, n - 1);
        // A shadow stencil may change only at an exact shared endpoint. Even
        // a locally small tolerance could put the query outside its bracket.
        if x.val == self.spots[hi] {
            let relative = x - self.stock(hi);
            if relative.d.iter().any(|d| d.abs() > 1e-14) {
                self.mark(relative);
                if self.left.get() && hi + 1 < n {
                    return hi + 1;
                }
            }
        }
        hi
    }
    pub(super) fn action_spot(&self, x: JumpJet, a: &CorporateAction) -> JumpJet {
        let (mapped, tie) = action_floor_shadow(x, a, self.left.get());
        if tie {
            self.mark(x);
        }
        mapped
    }
    #[allow(clippy::type_complexity)]
    pub(super) fn matrix(
        &self,
        l: f64,
        r: f64,
        component: EbComponent,
        share_oas: bool,
        scale: f64,
    ) -> Result<(Vec<Vec<(usize, JumpJet)>>, JumpJet), CbPricingError> {
        let n = self.spots.len();
        let tail = 4 * n;
        let source = tail + 8;
        let mut rows = vec![vec![]; source + 1];
        let mut rd = self.seed(
            self.market.instantaneous_rate(l, r),
            EbTwoNameRiskParameter::ParallelRate,
        );
        let mut q = self.seed(
            self.market.average_borrow_rate(l, r),
            EbTwoNameRiskParameter::Carry,
        ) + if matches!(component, EbComponent::Live { .. } | EbComponent::Equity) {
            jc(0.0)
        } else {
            self.seed(
                self.spreads.pending_borrow_shift,
                EbTwoNameRiskParameter::PendingBorrow,
            )
        };
        let mut sigma = self.seed(
            self.market.equity_surface.unwrap().flat_volatility,
            EbTwoNameRiskParameter::FlatVolatility,
        );
        let [mut li, le, lc] = self.model.intensities.at_end(r, self.risk);
        if let Some(law) = self.rolling_law {
            let seeds = law.event_seeds(self.market, l, r);
            rd.d = seeds[2];
            sigma.d = seeds[1];
            q.d = std::array::from_fn(|j| {
                seeds[5][j]
                    + if matches!(component, EbComponent::Live { .. } | EbComponent::Equity) {
                        0.0
                    } else {
                        self.seed(
                            self.spreads.pending_borrow_shift,
                            EbTwoNameRiskParameter::PendingBorrow,
                        )
                        .d[j]
                    }
            });
            li = JumpJet {
                val: self.market.average_hazard_rate(l, r),
                d: seeds[3],
            };
        }
        let alpha = jc(1.0)
            - self.seed(
                self.model.issuer_only_stock_loss,
                EbTwoNameRiskParameter::IssuerOnlyStockLoss,
            );
        let kappa = self
            .jumps
            .iter()
            .fold(jc(0.0), |s, (x, p)| s + (*x - 1.0) * *p);
        let recovery = match self.policy.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => recovery,
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fixed_cash_recovery,
        };
        let pending_rec = if let Some(p) = self.pledge {
            if matches!(component, EbComponent::Recovery) {
                (jc(1.0) - self.gamma())
                    * self.pledge_seed(
                        p.pending_unsecured_recovery,
                        EbPledgeRiskParameter::PendingUnsecuredRecovery,
                    )
            } else {
                self.pledge_seed(
                    p.pending_fixed_cash_recovery,
                    EbPledgeRiskParameter::PendingFixedCashRecovery,
                )
            }
        } else {
            self.seed(recovery, EbTwoNameRiskParameter::PendingCashRecovery)
        };
        let unsecured = self.pledge.is_none()
            && !matches!(component, EbComponent::Equity)
            && matches!(
                self.policy.issuer_default,
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { .. }
            );
        let top = self.stock(n - 1);
        // All extrapolation is through these explicit coupled affine tail
        // coordinates (a*Smax,b), never through negative grid weights.
        let interpolate = |state: usize, x: JumpJet| -> Vec<(usize, JumpJet)> {
            if state >= 2 {
                return vec![(state * n, jc(1.0))];
            }
            if x.val > top.val {
                return vec![(tail + 2 * state, x / top), (tail + 2 * state + 1, jc(1.0))];
            }
            let hi = self.interval(x);
            let lo = hi - 1;
            let w = (x - self.stock(lo)) / (self.stock(hi) - self.stock(lo));
            vec![(state * n + lo, jc(1.0) - w), (state * n + hi, w)]
        };
        for state in 0..4 {
            let issuer = state == 0 || state == 2;
            let equity = state < 2;
            let alive_obligation = match component {
                EbComponent::Live { .. } | EbComponent::Cash | EbComponent::Recovery => issuer,
                EbComponent::Share | EbComponent::Equity => issuer || !unsecured,
            };
            if !alive_obligation {
                continue;
            }
            let drift = rd - q
                + if issuer {
                    li * (jc(1.0) - alpha)
                } else {
                    jc(0.0)
                }
                + le
                + lc
                - self.jump_rate * kappa;
            for i in 0..n {
                let row = state * n + i;
                let s = if equity { self.stock(i) } else { jc(0.0) };
                let mut add = |col, rate: JumpJet| {
                    rows[row].push((col, rate));
                };
                if equity && i > 0 {
                    let down = self.stock(i) - self.stock(i - 1);
                    let up = if i + 1 < n {
                        self.stock(i + 1) - self.stock(i)
                    } else {
                        down
                    };
                    // Relative widths avoid squaring extreme stock units.
                    let (diffusion_down, diffusion_up) = if (s.val * s.val).is_normal()
                        && (down.val * (down.val + up.val)).is_normal()
                        && (up.val * (down.val + up.val)).is_normal()
                    {
                        let variance = sigma * sigma * (s * s);
                        (
                            variance / (down * (down + up)),
                            variance / (up * (down + up)),
                        )
                    } else {
                        let dl = down / s;
                        let du = up / s;
                        let weight = sigma * sigma / (dl + du);
                        (weight / dl, weight / du)
                    };
                    let tie = drift.val == 0.0 && drift.d.iter().any(|d| *d != 0.0);
                    if tie {
                        self.mark(drift);
                    }
                    let upwind = if tie {
                        !self.left.get()
                    } else {
                        drift.val >= 0.0
                    };
                    let positive = if upwind { drift } else { jc(0.0) };
                    let negative = if !upwind { -drift } else { jc(0.0) };
                    let lower = diffusion_down + negative * (s / down);
                    let upper = diffusion_up + positive * (s / up);
                    add(row, -lower - upper - self.jump_rate);
                    add(state * n + i - 1, lower);
                    for (col, w) in interpolate(state, s + up) {
                        add(col, upper * w);
                    }
                    for (x, p) in &self.jumps {
                        for (col, w) in interpolate(state, *x * s) {
                            add(col, self.jump_rate * *p * w);
                        }
                    }
                }
                let mut shock = |rate: JumpJet, dest: usize, post: JumpJet, kills_issuer: bool| {
                    add(row, -rate);
                    if kills_issuer {
                        match component {
                            EbComponent::Live {
                                principal,
                                ratio,
                                cash,
                            } => add(
                                source,
                                rate * self.closeout(post, principal, ratio, cash, false) / scale,
                            ),
                            EbComponent::Recovery if unsecured || self.pledge.is_some() => {
                                add(source, rate * pending_rec / scale)
                            }
                            EbComponent::Cash if !unsecured => {
                                add(source, rate * pending_rec / scale)
                            }
                            EbComponent::Share | EbComponent::Equity if !unsecured => {
                                for (col, w) in interpolate(dest, post) {
                                    add(col, rate * w);
                                }
                            }
                            _ => {}
                        }
                    } else {
                        for (col, w) in interpolate(dest, post) {
                            add(col, rate * w);
                        }
                    }
                };
                if issuer {
                    shock(li, if equity { 1 } else { 3 }, alpha * s, true);
                }
                if equity {
                    shock(le, if issuer { 2 } else { 3 }, jc(0.0), false);
                }
                if issuer || equity {
                    shock(lc, 3, jc(0.0), issuer);
                }
            }
            // Exact name-coupled ODEs for a_s*S+b_s. Diffusion vanishes;
            // the very same discrete jump mean enters drift and jump action.
            for part in 0..2 {
                let row = tail + 2 * state + part;
                let mut add = |col, rate: JumpJet| rows[row].push((col, rate));
                if equity && part == 0 {
                    add(row, drift + self.jump_rate * kappa);
                }
                let mut shock =
                    |rate: JumpJet, dest: usize, retention: JumpJet, kills_issuer: bool| {
                        add(row, -rate);
                        if kills_issuer {
                            match component {
                                EbComponent::Live {
                                    principal,
                                    ratio,
                                    cash,
                                } => {
                                    let coefficients = self
                                        .live_default_asymptote(retention, principal, ratio, cash);
                                    add(source, rate * coefficients[part] / scale);
                                }
                                EbComponent::Recovery
                                    if (unsecured || self.pledge.is_some()) && part == 1 =>
                                {
                                    add(source, rate * pending_rec / scale)
                                }
                                EbComponent::Cash if !unsecured && part == 1 => {
                                    add(source, rate * pending_rec / scale)
                                }
                                EbComponent::Share | EbComponent::Equity if !unsecured => add(
                                    tail + 2 * dest + part,
                                    rate * if part == 0 { retention } else { jc(1.0) },
                                ),
                                _ => {}
                            }
                        } else {
                            add(
                                tail + 2 * dest + part,
                                rate * if part == 0 { retention } else { jc(1.0) },
                            );
                        }
                    };
                if issuer {
                    shock(
                        li,
                        if equity { 1 } else { 3 },
                        if equity { alpha } else { jc(0.0) },
                        true,
                    );
                }
                if equity {
                    shock(le, if issuer { 2 } else { 3 }, jc(0.0), false);
                }
                if issuer || equity {
                    shock(lc, 3, jc(0.0), issuer);
                }
            }
        }
        // Discount is separated. The constant source coordinate grows at rd+z
        // so the discounted augmented exponential integrates immediate closeouts.
        let discount = rd
            + if share_oas {
                self.seed(
                    self.spreads.liquidity_oas,
                    EbTwoNameRiskParameter::LiquidityOas,
                )
            } else {
                jc(0.0)
            };
        rows[source].push((source, discount));
        for row in &mut rows {
            let mut combined = std::collections::BTreeMap::<usize, JumpJet>::new();
            for (j, v) in std::mem::take(row) {
                *combined.entry(j).or_insert(jc(0.0)) += v;
            }
            *row = combined.into_iter().collect();
        }
        Ok((rows, discount))
    }
    pub(super) fn evolve(
        &self,
        values: &[JumpJet],
        key: (usize, usize),
        l: f64,
        r: f64,
        component: EbComponent,
        share_oas: bool,
    ) -> Result<Vec<JumpJet>, CbPricingError> {
        let n = self.spots.len();
        let mut initial = values.to_vec();
        let top = self.stock(n - 1);
        let edges: [JumpJet; 8] = std::array::from_fn(|i| values[(i / 2) * n + n - 2 + i % 2]);
        let prior = self.affine.borrow();
        if let Some(tail) = prior.get(&key).filter(|tail| {
            tail.time == r
                && tail
                    .edges
                    .iter()
                    .zip(&edges)
                    .all(|(a, b)| a.val == b.val && a.d == b.d)
        }) {
            initial.extend(tail.coefficients);
        } else {
            for state in 0..4 {
                let slope = (values[state * n + n - 1] - values[state * n + n - 2])
                    / (self.stock(n - 1) - self.stock(n - 2));
                initial.push(slope * top);
                initial.push(values[state * n + n - 1] - slope * top);
            }
        }
        drop(prior);
        let scale = initial.iter().map(|v| v.val.abs()).fold(1.0_f64, f64::max)
            + match component {
                EbComponent::Live {
                    principal, ratio, ..
                } => principal + ratio * top.val,
                _ => 1.0,
            };
        initial.push(jc(scale));
        let (rows, discount) = self.matrix(l, r, component, share_oas, scale)?;
        let equity;
        let stock_operator = if matches!(component, EbComponent::Equity) {
            &rows
        } else {
            equity = self.matrix(l, r, EbComponent::Equity, false, 1.0)?.0;
            &equity
        };
        let mut stock = vec![0.0; 4 * n + 9];
        for state in 0..2 {
            stock[state * n..(state + 1) * n].copy_from_slice(&self.spots);
            stock[4 * n + 2 * state] = top.val;
        }
        let carry = self.market.instantaneous_rate(l, r) - self.market.average_borrow_rate(l, r);
        let mut constant = vec![1.0; 4 * n + 9];
        for state in 0..4 {
            constant[4 * n + 2 * state] = 0.0;
        }
        constant[4 * n + 8] = 0.0;
        let mut residual = 0.0_f64;
        for (i, row) in stock_operator.iter().take(4 * n).enumerate() {
            let mut sum = 0.0;
            let mut correction = 0.0;
            let mut stock_norm = 0.0;
            let mut mass = 0.0;
            let mut mass_norm = 0.0;
            for (j, v) in row {
                if !v.val.is_finite() || *j != i && v.val < -1e-13 {
                    return Err(CbPricingError::Solver(
                        "EB positive lifted generator/mass invariant".into(),
                    ));
                }
                let term = v.val * stock[*j];
                stock_norm += term.abs();
                let x = term - correction;
                let t = sum + x;
                correction = (t - sum) - x;
                sum = t;
                let weight = v.val * constant[*j];
                mass += weight;
                mass_norm += weight.abs();
            }
            // An annualized rate can be O(1/Δt). Retain the absolute
            // diagnostics but allow for roundoff in the cancelling row.
            let roundoff = 16.0 * f64::EPSILON;
            if !mass.is_finite() || mass.abs() > 1e-11 + roundoff * mass_norm {
                return Err(CbPricingError::Solver(
                    "EB positive lifted generator/mass invariant".into(),
                ));
            }
            let error = (sum - carry * stock[i]).abs();
            if !error.is_finite() || error > 1e-10 * (1.0 + top.val) + roundoff * stock_norm {
                return Err(CbPricingError::Solver(
                    "EB lifted stock martingale residual".into(),
                ));
            }
            residual = residual.max(error);
        }
        self.martingale.set(self.martingale.get().max(residual));
        let mut nu = 1.0_f64;
        for (i, row) in rows.iter().enumerate() {
            let diagonal = row
                .iter()
                .filter(|(j, _)| *j == i)
                .map(|(_, v)| v.val)
                .sum::<f64>();
            nu = nu.max(-diagonal);
        }
        // Freeze a strict local dominance neighborhood, including the discount
        // source coordinate. No derivative of a max/dominating-rate selection.
        nu = 1.25 * (nu + discount.val.abs() + 1.0);
        if let Some(g) = self.geometry {
            nu = nu.max(g.uniformization_rate);
        }
        let mut p = rows;
        for (i, row) in p.iter_mut().enumerate() {
            for (_, v) in row.iter_mut() {
                *v = *v / nu;
            }
            if let Some((_, d)) = row.iter_mut().find(|(j, _)| *j == i) {
                *d += jc(1.0);
            } else {
                row.push((i, jc(1.0)));
            }
        }
        let norm = p
            .iter()
            .map(|r| r.iter().map(|(_, x)| x.val.abs()).sum::<f64>())
            .fold(1.0_f64, f64::max);
        let dnorm = (0..self.risk.len() + self.pledge_risk.len())
            .map(|j| {
                p.iter()
                    .map(|r| r.iter().map(|(_, x)| x.d[j].abs()).sum::<f64>())
                    .fold(0.0_f64, f64::max)
            })
            .fold(0.0_f64, f64::max);
        let pieces = (nu * (r - l) / 8.0).ceil().max(1.0) as usize;
        if pieces > self.numerics.max_transport_work {
            return Err(limit("EB uniformization slab budget"));
        }
        let dt = (r - l) / pieces as f64;
        let mean = nu * dt;
        for _ in 0..pieces {
            let vmax = initial.iter().map(|x| x.val.abs()).fold(0.0_f64, f64::max);
            let dmax = initial
                .iter()
                .flat_map(|x| x.d)
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            let mut term = initial.clone();
            let mut weight = (-mean).exp();
            let mut result: Vec<_> = term.iter().map(|v| *v * weight).collect();
            let mut converged = false;
            let mut norm_power = 1.0;
            for k in 0..self.numerics.max_uniformization_terms {
                let ratio = mean * norm / (k + 2) as f64;
                let next_weight = weight * mean / (k + 1) as f64;
                if ratio < 1.0 {
                    let tail = next_weight * norm_power * norm / (1.0 - ratio);
                    let first = tail * ((k + 1) as f64 + ratio / (1.0 - ratio));
                    let bound = (tail * (vmax + dmax) + first * dnorm * vmax / norm)
                        * (-discount.val * dt).exp();
                    if bound < self.numerics.poisson_tail_tolerance {
                        self.tail.set(self.tail.get() + bound);
                        converged = true;
                        break;
                    }
                }
                let work = p
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>()
                    .checked_mul(33)
                    .and_then(|n| n.checked_add(self.work.get()))
                    .filter(|n| *n <= self.numerics.max_transport_work)
                    .ok_or_else(|| limit("EB uniformization work budget"))?;
                // Count every started slab, including consistency shadows.
                if k == 0 {
                    charge_pide_work(0, 1)?;
                }
                self.work.set(work);
                term = p
                    .iter()
                    .map(|row| row.iter().fold(jc(0.0), |sum, (j, w)| sum + *w * term[*j]))
                    .collect();
                weight = next_weight;
                norm_power *= norm;
                for (i, x) in term.iter().enumerate() {
                    result[i] += *x * weight;
                }
            }
            if !converged {
                return Err(CbPricingError::Solver(
                    "EB primal/tangent Poisson tail tolerance exhausted".into(),
                ));
            }
            let df = (-discount * dt).exp();
            for x in &mut result {
                *x *= df;
            }
            // The source coordinate is exactly constant after deterministic discount.
            *result.last_mut().unwrap() = jc(scale);
            initial = result;
        }
        self.steps.set(self.steps.get() + pieces);
        if initial
            .iter()
            .any(|v| !v.val.is_finite() || v.d.iter().any(|x| !x.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        self.affine.borrow_mut().insert(
            key,
            EbAffineContinuation {
                time: l,
                edges: std::array::from_fn(|i| initial[(i / 2) * n + n - 2 + i % 2]),
                coefficients: std::array::from_fn(|i| initial[4 * n + i]),
            },
        );
        Ok(initial[..4 * n].to_vec())
    }
    pub(super) fn interpolate(
        &self,
        values: &[JumpJet],
        state: usize,
        s: JumpJet,
    ) -> Result<JumpJet, CbPricingError> {
        let n = self.spots.len();
        let slice = &values[state * n..(state + 1) * n];
        if state >= 2 {
            return checked_eb_value(slice[0]);
        }
        let hi = self.interval(s);
        let lo = hi - 1;
        let value = slice[lo]
            + (s - self.stock(lo)) / (self.stock(hi) - self.stock(lo)) * (slice[hi] - slice[lo]);
        if value.val < -1e-9 || !value.val.is_finite() {
            return Err(invalid(
                "EB affine continuation outside positive claim domain",
            ));
        }
        checked_eb_value(value)
    }
    pub(super) fn pending(&self, start: Date, end: Date) -> Result<EbBasis, CbPricingError> {
        let contract = self.bond()?;
        self.affine
            .borrow_mut()
            .retain(|(component, _), _| *component < 2);
        self.cohorts.set(self.cohorts.get() + 1);
        let n = self.spots.len();
        let unsecured = self.pledge.is_none()
            && matches!(
                self.policy.issuer_default,
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { .. }
            );
        let mut share: Vec<_> = (0..4 * n)
            .map(|i| {
                if i / n < 2 && (!unsecured || i / n == 0) {
                    self.stock(i % n) * if i / n == 1 { self.gamma() } else { jc(1.0) }
                } else {
                    jc(0.0)
                }
            })
            .collect();
        let mut share_cash = vec![jc(0.0); 4 * n];
        let mut cash: Vec<_> = (0..4 * n)
            .map(|i| jc(f64::from(i / n == 0 || i / n == 2)))
            .collect();
        let mut recovery = share_cash.clone();
        let left = (start - self.market.valuation_date) as f64 / 365.0;
        let right = (end - self.market.valuation_date) as f64 / 365.0;
        let mut times = self.numerics.clock(left, right)?;
        self.append_times(self.market.valuation_date, right, &mut times);
        times.extend(self.market.curve_knot_times(right));
        let dated_default = if self.rolling_law.is_some() {
            pending_default_date(contract)?
        } else {
            None
        };
        if let Some(d) = dated_default {
            times.push((d - self.market.valuation_date) as f64 / 365.0);
        }
        let maps = delivery_passive_maps(contract, self.market, start, end)?;
        times.extend(
            maps.keys()
                .map(|d| (*d - self.market.valuation_date) as f64 / 365.0),
        );
        times.retain(|t| *t >= left && *t <= right);
        times.sort_by(f64::total_cmp);
        times.dedup();
        for w in times.windows(2).rev() {
            let date = self
                .market
                .valuation_date
                .add_days((w[1] * 365.0).round() as i32);
            if (date - self.market.valuation_date) as f64 / 365.0 == w[1] {
                if dated_default == Some(date) {
                    share.fill(jc(0.0));
                    share_cash.fill(jc(0.0));
                    cash.fill(jc(0.0));
                    let rec = match self.policy.issuer_default {
                        EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                            self.seed(recovery, EbTwoNameRiskParameter::PendingCashRecovery)
                        }
                        _ => jc(0.0),
                    };
                    for (i, r) in recovery.iter_mut().enumerate() {
                        *r = if i / n == 0 || i / n == 2 {
                            rec
                        } else {
                            jc(0.0)
                        };
                    }
                }
                for a in maps.get(&date).into_iter().flatten().rev() {
                    let factor = pending_action_factor(a, &self.pending_policy())?;
                    let amount = if self.policy.dividend_entitlement
                        == PendingDividendEntitlement::FromElection
                    {
                        match a {
                            CorporateAction::Dividend {
                                amount_per_share, ..
                            } => *amount_per_share,
                            CorporateAction::EquityDistribution {
                                cash_dividend_per_share,
                                ..
                            } => *cash_dividend_per_share,
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };
                    let old = share.clone();
                    let oldcash = share_cash.clone();
                    for i in 0..4 * n {
                        let state = i / n;
                        let x = if state < 2 {
                            self.action_spot(self.stock(i % n), a)
                        } else {
                            jc(0.0)
                        };
                        let entitled = if state < 2 && (!unsecured || state == 0) {
                            jc(amount) * if state == 1 { self.gamma() } else { jc(1.0) }
                        } else {
                            jc(0.0)
                        };
                        share[i] = self.interpolate(&old, state, x)? * factor + entitled;
                        share_cash[i] = self.interpolate(&oldcash, state, x)? * factor + entitled;
                    }
                }
            }
            let stock: Vec<_> = share
                .iter()
                .zip(&share_cash)
                .map(|(s, c)| *s - *c)
                .collect();
            let stock = self.evolve(
                &stock,
                (2, 0),
                w[0],
                w[1],
                EbComponent::Share,
                self.spreads.include_pending_share_oas,
            )?;
            share_cash = self.evolve(&share_cash, (3, 0), w[0], w[1], EbComponent::Share, true)?;
            share = stock
                .iter()
                .zip(&share_cash)
                .map(|(s, c)| *s + *c)
                .collect();
            cash = self.evolve(&cash, (4, 0), w[0], w[1], EbComponent::Cash, true)?;
            recovery = self.evolve(&recovery, (5, 0), w[0], w[1], EbComponent::Recovery, true)?;
        }
        self.affine
            .borrow_mut()
            .retain(|(component, _), _| *component < 2);
        Ok(EbBasis {
            share,
            share_cash,
            cash,
            recovery,
        })
    }
}
impl DeliveryTransport for EbContext<'_> {
    fn reverse_exercise_tie(&self, a: JumpJet, ab: JumpJet, b: JumpJet, bb: JumpJet) -> bool {
        let mut ties = self.exercise_ties.get();
        for (j, tie) in ties.iter_mut().enumerate() {
            *tie |= (a.d[j] - b.d[j]).abs() > 1e-10 * (1.0 + a.d[j].abs().max(b.d[j].abs()))
                || (ab.d[j] - bb.d[j]).abs() > 1e-10 * (1.0 + ab.d[j].abs().max(bb.d[j].abs()));
        }
        self.exercise_ties.set(ties);
        self.left.get()
    }
    fn dimensions(&self) -> usize {
        4 * self.spots.len()
    }
    fn primary_spot(&self, i: usize) -> f64 {
        if i / self.spots.len() < 2 {
            self.spots[i % self.spots.len()]
        } else {
            0.0
        }
    }
    fn reserve(&self, s: usize, n: usize) -> Result<(), CbPricingError> {
        let cells = self
            .dimensions()
            .checked_add(9)
            .and_then(|x| x.checked_mul(33))
            .and_then(|x| {
                n.checked_add(8)?
                    .checked_mul(2)?
                    .checked_mul(s)?
                    .checked_add(24)?
                    .checked_mul(x)
            })
            .and_then(|x| {
                self.dimensions()
                    .checked_add(9)
                    .and_then(|r| r.checked_mul(self.jumps.len() * 2 + 20))
                    .and_then(|r| r.checked_mul(33 * 2))
                    .and_then(|r| x.checked_add(r))
            })
            .filter(|x| *x <= self.numerics.max_working_cells)
            .ok_or_else(|| limit("EB name/legal state and tangent storage"))?;
        self.peak.set(cells);
        Ok(())
    }
    fn append_times(&self, _: Date, horizon: f64, times: &mut Vec<f64>) {
        if let Some(g) = self.geometry {
            times.extend(
                g.coefficient_times
                    .iter()
                    .copied()
                    .filter(|t| *t <= horizon),
            );
        }

        times.extend(
            self.model
                .intensities
                .end_times
                .iter()
                .copied()
                .filter(|t| *t <= horizon),
        );
    }
    fn has_election(&self, _: Date) -> bool {
        true
    }
    fn secondary_actions(&self, _: Date) -> Vec<&CorporateAction> {
        vec![]
    }
    fn action_value(
        &self,
        v: &[JumpJet],
        i: usize,
        a: &CorporateAction,
        _: usize,
    ) -> Result<JumpJet, CbPricingError> {
        let state = i / self.spots.len();
        self.interpolate(
            v,
            state,
            if state < 2 {
                self.action_spot(self.stock(i % self.spots.len()), a)
            } else {
                jc(0.0)
            },
        )
    }
    fn election(
        &self,
        e: &DeliveryEngine<'_>,
        date: Date,
        terms: (f64, f64),
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let d = resolve_delivery_election(
            e.contract,
            date,
            1.0,
            e.market.spot,
            &self.pending_policy(),
            true,
            Some(terms),
        )?;
        let basis = self.pending(date, d.settlement_date)?;
        let mut value = vec![jc(0.0); self.dimensions()];
        let mut cash = value.clone();
        for i in 0..value.len() {
            let state = i / self.spots.len();
            if state == 0 || state == 2 {
                let spot = if state == 0 {
                    self.stock(i % self.spots.len())
                } else {
                    jc(0.0)
                };
                let equity = spot * d.shares;
                let recovery_base = if self.pledge.is_some() {
                    equity
                } else {
                    equity + d.fixed_cash
                };
                let fixed = basis.cash[i] * d.fixed_cash + basis.recovery[i] * recovery_base;
                value[i] = basis.share[i] * d.shares + fixed;
                cash[i] = basis.share_cash[i] * d.shares + fixed;
            }
        }
        Ok((value, cash))
    }
    fn transport(
        &self,
        _: &ConvertibleMarketSnapshot,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        _: Option<usize>,
        _: bool,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        let contract = self.bond()?;
        let date = crate::afv::conversion_eligibility_date(contract, l);
        let ratio = conversion_terms_at(contract, Some(date), true).1;
        Ok((
            self.evolve(
                v,
                (0, 0),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: false,
                },
                true,
            )?,
            self.evolve(
                b,
                (1, 0),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: true,
                },
                true,
            )?,
        ))
    }
    fn begin_rollback(&self) {
        let _ = charge_pide_work(1, 0);
        self.affine.borrow_mut().clear();
    }
    fn transport_live(
        &self,
        _: &DeliveryEngine<'_>,
        row: usize,
        v: &[JumpJet],
        b: &[JumpJet],
        l: f64,
        r: f64,
        p: f64,
        ratio: f64,
    ) -> Result<(Vec<JumpJet>, Vec<JumpJet>), CbPricingError> {
        Ok((
            self.evolve(
                v,
                (0, row),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: false,
                },
                true,
            )?,
            self.evolve(
                b,
                (1, row),
                l,
                r,
                EbComponent::Live {
                    principal: p,
                    ratio,
                    cash: true,
                },
                true,
            )?,
        ))
    }
    fn transport_steps(&self) -> usize {
        self.steps.get()
    }
}

/// Explicit two-name marked default law with coupled affine tails and
/// fixed-rate, primal-and-tangent-controlled uniformization.
#[allow(clippy::too_many_arguments)]
pub fn price_eb_two_name_jump_delivery_with_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
) -> Result<EbTwoNameDeliveryReport, CbPricingError> {
    Ok(eb_price(
        c,
        m,
        model,
        claim,
        delivery,
        None,
        clauses,
        spreads,
        numerics,
        risk,
        &[],
        None,
    )?
    .pricing)
}

pub(super) fn eb_parameter_boundary(
    parameter: EbTwoNameRiskParameter,
    market: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    delivery: &EbTwoNameDeliveryPolicy,
) -> bool {
    use EbTwoNameRiskParameter::*;
    match parameter {
        IssuerIntensityPillar(i) => model.intensities.issuer_only[i] == 0.0,
        UnderlyingIntensityPillar(i) => model.intensities.underlying_only[i] == 0.0,
        CommonIntensityPillar(i) => model.intensities.common[i] == 0.0,
        IssuerOnlyStockLoss => {
            model.issuer_only_stock_loss == 0.0 || model.issuer_only_stock_loss == 1.0
        }
        FlatVolatility => market.equity_surface.unwrap().flat_volatility == 0.0,
        JumpIntensity => matches!(
            model.nondefault_jumps,
            Some(CcbJumpModel::Merton { lambda: 0.0, .. } | CcbJumpModel::Kou { lambda: 0.0, .. })
        ),
        MertonStdDev => matches!(
            model.nondefault_jumps,
            Some(CcbJumpModel::Merton { sigma_j: 0.0, .. })
        ),
        KouUpProbability => matches!(
            model.nondefault_jumps,
            Some(CcbJumpModel::Kou {
                p_up: 0.0 | 1.0,
                ..
            })
        ),
        LiveCashRecovery => match model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => {
                recovery == 0.0 || recovery == 1.0
            }
            EbLiveDefaultSettlement::GreaterOfCashAndShares { cash_recovery, .. } => {
                cash_recovery == 0.0 || cash_recovery == 1.0
            }
            _ => false,
        },
        PendingCashRecovery => match delivery.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                recovery == 0.0 || recovery == 1.0
            }
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fixed_cash_recovery == 0.0 || fixed_cash_recovery == 1.0,
        },
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_eb_inputs(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: Option<&EbPledgeCloseoutTerms>,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
) -> Result<(ConvertibleMarketSnapshot, bool), CbPricingError> {
    if let Some(p) = pledge {
        p.validate(model, delivery)?;
    }
    if risk.parameters.len() + pledge_risk.len() > 32
        || pledge_risk
            .iter()
            .enumerate()
            .any(|(i, p)| pledge_risk[..i].contains(p))
    {
        return Err(invalid("duplicate or excessive EB tangent lanes"));
    }
    let dead = matches!(
        claim,
        EbTwoNameClaim::FrozenDelivery {
            state: EbNameState::UnderlyingDefaulted | EbNameState::BothDefaulted,
            ..
        }
    );
    if dead && m.spot != 0.0 {
        return Err(invalid("equity-dead EB frozen state requires S=0"));
    }
    let volatility = m
        .equity_surface
        .as_ref()
        .ok_or_else(|| invalid("delivery volatility missing"))?
        .flat_volatility;
    if !nonnegative(volatility) {
        return Err(invalid("invalid delivery volatility"));
    }
    let mut market = m.clone();
    if dead || market.spot == 0.0 {
        market.spot = 1.0;
        if let Some(s) = &mut market.equity_surface {
            s.spot = 1.0;
        }
    }
    market.validate_for_pricing()?;
    if matches!(claim, EbTwoNameClaim::LiveConvertible) {
        c.validate_market_identity(m)?;
    } else if c.spec.spec.venue != m.venue || c.spec.spec.currency != m.currency {
        return Err(invalid("EB market identity mismatch"));
    }
    if m.credit_curve.is_some()
        || m.credit_recovery.is_some()
        || c.spec.spec.default_terms.default_date.is_some()
        || c.event_book
            .events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Default))
        || c.spec.spec.credit_support.secured
        || c.spec.spec.credit_support.guarantor.is_some()
        || m.cross_currency.is_some()
        || m.equity_smile.is_some()
    {
        return Err(CbPricingError::UnsupportedClause("EB explicit marked law excludes legacy credit/recovery/default/support/FX/smile inputs".into()));
    }
    model.intensities.validate_directions(risk.parameters)?;
    let fraction = |x: f64| x.is_finite() && (0.0..=1.0).contains(&x);
    if !fraction(model.issuer_only_stock_loss)
        || !match model.live_default {
            EbLiveDefaultSettlement::CashFractionOfPrincipal { recovery } => fraction(recovery),
            EbLiveDefaultSettlement::PostDefaultShares {
                fraction_of_conversion_shares,
            } => fraction(fraction_of_conversion_shares),
            EbLiveDefaultSettlement::GreaterOfCashAndShares {
                cash_recovery,
                fraction_of_conversion_shares,
            } => fraction(cash_recovery) && fraction(fraction_of_conversion_shares),
        }
        || !match delivery.issuer_default {
            EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery } => {
                fraction(recovery)
            }
            EbPendingIssuerDefault::SegregatedShares {
                fixed_cash_recovery,
            } => fraction(fixed_cash_recovery),
        }
    {
        return Err(invalid("invalid EB retention/closeout fraction"));
    }
    if !spreads.liquidity_oas.is_finite() || !spreads.pending_borrow_shift.is_finite() {
        return Err(invalid("invalid EB spreads"));
    }
    numerics.validate_grid()?;
    for p in risk.parameters {
        use EbTwoNameRiskParameter::*;
        match p {
            LiveCashRecovery
                if matches!(
                    model.live_default,
                    EbLiveDefaultSettlement::PostDefaultShares { .. }
                ) =>
            {
                return Err(invalid("EB live cash recovery is absent"));
            }
            JumpIntensity | MertonMean | MertonStdDev | KouUpProbability | KouUpDecay
            | KouDownDecay
                if model.nondefault_jumps.is_none() =>
            {
                return Err(invalid("EB nondefault jump direction is absent"));
            }
            MertonMean | MertonStdDev
                if !matches!(model.nondefault_jumps, Some(CcbJumpModel::Merton { .. })) =>
            {
                return Err(invalid("EB Merton direction on another jump law"));
            }
            KouUpProbability | KouUpDecay | KouDownDecay
                if !matches!(model.nondefault_jumps, Some(CcbJumpModel::Kou { .. })) =>
            {
                return Err(invalid("EB Kou direction on another jump law"));
            }
            _ => {}
        }
    }
    Ok((market, dead))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eb_price(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: Option<&EbPledgeCloseoutTerms>,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
    geometry: Option<&EbPanelGeometry>,
) -> Result<EbPledgedDeliveryReport, CbPricingError> {
    Ok(eb_price_measured(
        c,
        m,
        model,
        claim,
        delivery,
        pledge,
        clauses,
        spreads,
        numerics,
        risk,
        pledge_risk,
        geometry,
    )?
    .0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eb_price_measured(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: &EbTwoNameJumpModel,
    claim: EbTwoNameClaim<'_>,
    delivery: &EbTwoNameDeliveryPolicy,
    pledge: Option<&EbPledgeCloseoutTerms>,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    numerics: &EbTwoNamePideConfig,
    risk: &EbTwoNameTangentRequest<'_>,
    pledge_risk: &[EbPledgeRiskParameter],
    geometry: Option<&EbPanelGeometry>,
) -> Result<(EbPledgedDeliveryReport, usize), CbPricingError> {
    let (market, dead) = validate_eb_inputs(
        c,
        m,
        model,
        claim,
        delivery,
        pledge,
        spreads,
        numerics,
        risk,
        pledge_risk,
    )?;
    let n = numerics;
    let cfg = JumpAfvPideConfig {
        jump_nodes: n.jump_nodes,
        jump_tail_tolerance: n.jump_tail_tolerance,
        max_legal_states: n.max_legal_states / 4,
        max_jump_work: n.max_transport_work,
        ..Default::default()
    };
    let law = model.jump_law(&cfg, &market, risk.parameters, geometry)?;
    // Select a fixed integer-width chart whose last two positive nodes lie
    // beyond every admitted terminal/closeout cash-to-share switch and cash
    // action floor. A cash-only finite grid is not an equity tail closure.
    let mut tail_threshold = c.spec.spec.conversion.initial_price.max(f64::MIN_POSITIVE);
    if matches!(claim, EbTwoNameClaim::LiveConvertible) {
        let cash = c
            .event_book
            .events
            .iter()
            .map(|e| match e.kind {
                EventKind::IssuerCall { price, .. } | EventKind::HolderPut { price, .. } => price,
                _ => e.cash_amount,
            })
            .fold(c.spec.spec.face_per_unit, f64::max);
        let mut ratio = c.state.conversion_ratio;
        for &date in &c.event_grid.dates {
            ratio = ratio.min(conversion_terms_at(c, Some(date), true).1);
        }
        if ratio > 0.0 {
            tail_threshold = tail_threshold.max(cash / ratio);
        }
    }
    for a in &c.spec.spec.corporate_actions {
        tail_threshold += match a {
            CorporateAction::Dividend {
                amount_per_share, ..
            } => *amount_per_share,
            CorporateAction::EquityDistribution {
                cash_dividend_per_share,
                ..
            } => *cash_dividend_per_share,
            _ => 0.0,
        };
    }
    tail_threshold += m.dividends.iter().map(|d| d.amount).sum::<f64>();
    let root = JumpJet {
        val: market.spot,
        d: std::array::from_fn(|i| {
            f64::from(risk.parameters.get(i) == Some(&EbTwoNameRiskParameter::Spot) && m.spot > 0.0)
        }),
    };
    let a = jc(n.log_half_width);
    let b = jc(4.0_f64.ln());
    let d = jc((4.0 * tail_threshold).ln()) - root.ln();
    let shift = a.val.max(b.val).max(d.val);
    let width = jc(shift) + ((a - shift).exp() + (b - shift).exp() + (d - shift).exp()).ln();
    let mut coordinates = vec![jc(0.0)];
    coordinates.extend(
        (0..n.spot_nodes)
            .map(|i| root * (width * (-1.0 + 2.0 * i as f64 / (n.spot_nodes - 1) as f64)).exp()),
    );
    if let Some(g) = geometry {
        coordinates = g.spots.iter().map(|s| jc(*s)).collect();
    }
    let spots: Vec<_> = coordinates.iter().map(|s| s.val).collect();
    if spots.iter().any(|x| !x.is_finite()) || spots.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid("EB stock grid overflow"));
    }
    let context = EbContext {
        contract: Some(c),
        market: &market,
        model,
        policy: delivery,
        spreads,
        numerics: n,
        risk: risk.parameters,
        pledge,
        pledge_risk,
        collateral_shares: Default::default(),
        segregated_fraction: Default::default(),
        geometry,
        rolling_law: None,
        spots,
        coordinates,
        left: std::cell::Cell::new(false),
        exercise_ties: std::cell::Cell::new([false; 32]),
        jumps: law.tangent_bins,
        jump_rate: JumpJet {
            val: law.lambda,
            d: std::array::from_fn(|i| {
                f64::from(risk.parameters.get(i) == Some(&EbTwoNameRiskParameter::JumpIntensity))
            }),
        },
        affine: std::cell::RefCell::new(std::collections::BTreeMap::new()),
        work: std::cell::Cell::new(0),
        steps: std::cell::Cell::new(0),
        peak: std::cell::Cell::new(0),
        tail: std::cell::Cell::new(0.0),
        martingale: std::cell::Cell::new(0.0),
        kinks: std::cell::Cell::new([false; 32]),
        cohorts: std::cell::Cell::new(0),
    };
    context.reserve(1, 0)?;
    let run = || -> Result<_, CbPricingError> {
        let (price, cash, states) = match claim {
            EbTwoNameClaim::FrozenDelivery { delivery: d, state } => {
                charge_pide_work(1, 0)?;
                if d.election_date > m.valuation_date
                    || d.settlement_date < d.election_date
                    || [d.shares, d.fixed_cash, d.election_value_for_recovery]
                        .iter()
                        .any(|x| !nonnegative(*x))
                {
                    return Err(invalid("invalid frozen EB chronology/entitlement"));
                }
                if d.settlement_date <= m.valuation_date {
                    (jc(0.0), jc(0.0), 4)
                } else {
                    let b = context.pending(m.valuation_date, d.settlement_date)?;
                    let mut shares = d.shares;
                    for (_, actions) in
                        delivery_passive_maps(c, &market, d.election_date, m.valuation_date)?
                    {
                        for action in actions {
                            shares *= pending_action_factor(&action, &context.pending_policy())?;
                        }
                    }
                    let stock = if dead {
                        jc(0.0)
                    } else {
                        context.seed(m.spot, EbTwoNameRiskParameter::Spot)
                    };
                    let s = state.index();
                    let fixed = context.interpolate(&b.cash, s, stock)? * d.fixed_cash
                        + context.interpolate(&b.recovery, s, stock)?
                            * if pledge.is_some() {
                                (d.election_value_for_recovery - d.fixed_cash).max(0.0)
                            } else {
                                d.election_value_for_recovery
                            };
                    (
                        context.interpolate(&b.share, s, stock)? * shares + fixed,
                        context.interpolate(&b.share_cash, s, stock)? * shares + fixed,
                        4,
                    )
                }
            }
            EbTwoNameClaim::LiveConvertible => {
                let horizon = (c.spec.spec.maturity_date - c.valuation_date) as f64 / 365.0;
                let steps = (horizon * n.time_steps_per_year as f64).ceil().max(1.0);
                if steps > n.max_transport_work as f64 {
                    return Err(limit("EB time budget"));
                }
                let cfg = JumpAfvPideConfig {
                    afv: AfvPdeConfig {
                        spot_nodes: n.spot_nodes,
                        time_steps: steps as usize,
                        log_half_width: n.log_half_width,
                        max_working_cells: n.max_working_cells,
                        smoothing_width: n.smoothing_width,
                        future_trigger_mode: crate::state::FutureTriggerMode::ExactDiscreteState,
                        ..Default::default()
                    },
                    ..cfg
                };
                let policy = context.pending_policy();
                let result = delivery_engine_full(
                    c,
                    &market,
                    None,
                    &cfg,
                    &policy,
                    clauses,
                    &[],
                    spreads,
                    None,
                    Some(&context),
                )?;
                if c.closed_lifecycle() {
                    return Ok((jc(0.0), jc(0.0), 0));
                }
                let spot = context.seed(m.spot, EbTwoNameRiskParameter::Spot);
                (
                    context.interpolate(&result.value, 0, spot)?,
                    context.interpolate(&result.cash, 0, spot)?,
                    result.states * 4,
                )
            }
        };
        Ok((checked_eb_value(price)?, checked_eb_value(cash)?, states))
    };
    let (price, cash, states) = run()?;
    let candidates = context.kinks.get();
    let ties = context.exercise_ties.get();
    let mut unavailable = [false; 32];
    if candidates.iter().chain(&ties).any(|v| *v) {
        context.left.set(true);
        context.affine.borrow_mut().clear();
        let (other, other_cash, _) = run()?;
        for (j, flag) in unavailable[..risk.parameters.len() + pledge_risk.len()]
            .iter_mut()
            .enumerate()
        {
            *flag = context.slope_changed(&price, &other, j, m.spot)
                || context.slope_changed(&cash, &other_cash, j, m.spot);
        }
    }
    if price.val < -1e-9 || cash.val < -1e-9 || cash.val > price.val + 1e-8 {
        return Err(invalid("EB positive total/cash decomposition failed"));
    }
    let sensitivities = risk
        .parameters
        .iter()
        .enumerate()
        .map(|(j, &parameter)| {
            let unavailable = dead && parameter == EbTwoNameRiskParameter::Spot || unavailable[j];
            let boundary = eb_parameter_boundary(parameter, &market, model, delivery);
            let status = if unavailable {
                if ties[j] && !candidates[j] {
                    DeliveryDerivativeStatus::ExerciseTie
                } else {
                    DeliveryDerivativeStatus::InterpolationKnot
                }
            } else if states > 0 && boundary {
                DeliveryDerivativeStatus::ParameterBoundary
            } else {
                DeliveryDerivativeStatus::SmoothBranch
            };
            EbTwoNameSensitivity {
                parameter,
                price: (!unavailable).then_some(price.d[j]),
                cash_component: (!unavailable).then_some(cash.d[j]),
                status,
            }
        })
        .collect();
    let refinement_price_change = if n.validate_refinement {
        let mut refine = n.clone();
        refine.spot_nodes = refine
            .spot_nodes
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| limit("EB refinement space"))?;
        refine.time_steps_per_year = refine
            .time_steps_per_year
            .checked_mul(2)
            .ok_or_else(|| limit("EB refinement time"))?;
        refine.validate_refinement = false;
        Some(
            eb_price(
                c,
                m,
                model,
                claim,
                delivery,
                pledge,
                clauses,
                spreads,
                &refine,
                &EbTwoNameTangentRequest { parameters: &[] },
                &[],
                None,
            )?
            .pricing
            .dirty_value
                - price.val,
        )
    } else {
        None
    };
    let pledge_sensitivities = pledge_risk
        .iter()
        .enumerate()
        .map(|(k, &parameter)| {
            let j = risk.parameters.len() + k;
            EbPledgeSensitivity {
                parameter,
                price: (!unavailable[j]).then_some(price.d[j]),
                cash_component: (!unavailable[j]).then_some(cash.d[j]),
                status: if unavailable[j] {
                    if ties[j] && !candidates[j] {
                        DeliveryDerivativeStatus::ExerciseTie
                    } else {
                        DeliveryDerivativeStatus::InterpolationKnot
                    }
                } else if states > 0
                    && pledge.is_some_and(|p| match parameter {
                        EbPledgeRiskParameter::LiveCoverage => p.live_coverage == 0.0,
                        EbPledgeRiskParameter::LiquidationHaircut => {
                            p.liquidation_haircut == 0.0 || p.liquidation_haircut == 1.0
                        }
                        EbPledgeRiskParameter::PendingSegregatedFraction => {
                            p.pending_segregated_fraction == 0.0
                                || p.pending_segregated_fraction == 1.0
                        }
                        EbPledgeRiskParameter::PendingUnsecuredRecovery => {
                            p.pending_unsecured_recovery == 0.0
                                || p.pending_unsecured_recovery == 1.0
                        }
                        EbPledgeRiskParameter::PendingFixedCashRecovery => {
                            p.pending_fixed_cash_recovery == 0.0
                                || p.pending_fixed_cash_recovery == 1.0
                        }
                    })
                {
                    DeliveryDerivativeStatus::ParameterBoundary
                } else {
                    DeliveryDerivativeStatus::SmoothBranch
                },
            }
        })
        .collect();
    Ok((
        EbPledgedDeliveryReport {
            pledge_sensitivities,
            pricing: EbTwoNameDeliveryReport {
                dirty_value: price.val,
                cash_component: cash.val,
                sensitivities,
                legal_states: states,
                pending_cohorts: context.cohorts.get(),
                transport_steps: context.steps.get(),
                max_martingale_residual: context.martingale.get(),
                uniformization_tail_bound: context.tail.get(),
                peak_working_cells: context.peak.get(),
                refinement_price_change,
            },
        },
        context.work.get(),
    ))
}
