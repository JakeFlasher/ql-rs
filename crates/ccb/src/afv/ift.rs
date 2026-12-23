//! Forward-mode differentiation of local AFV coefficients and projections.
//! Linear-system tangents use the primal factors, not additional PDE solves.
use super::*;
use crate::resolve::corporate_action_spot;
use ql_ad::{Dual, Real};

pub(crate) type Jet<const N: usize = 5> = Dual<N>;
fn c<const N: usize>(x: f64) -> Jet<N> {
    Jet::from_value(x)
}
fn bounded<const N: usize>(x: Jet<N>, lo: f64, hi: f64) -> Jet<N> {
    x.max_val(c(lo)).min_val(c(hi))
}
fn maximum<const N: usize>(a: Jet<N>, b: Jet<N>, width: f64) -> Jet<N> {
    if width <= 0.0
        && (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs().max(b.val.abs()))
    {
        // A zero-width obstacle is a branch, not a smoothing interval.  Keep
        // the first (left) shadow deterministically and never manufacture a
        // half-weight derivative at the tie.
        return a;
    }
    let weight = smooth_heaviside_weight(a.val - b.val, width);
    Jet {
        val: smooth_max(a.val, b.val, width),
        d: std::array::from_fn(|j| weight * a.d[j] + (1.0 - weight) * b.d[j]),
    }
}
fn minimum<const N: usize>(a: Jet<N>, b: Jet<N>, width: f64) -> Jet<N> {
    -maximum(-a, -b, width)
}
fn smooth_heaviside_weight(difference: f64, width: f64) -> f64 {
    if width <= 0.0 {
        if difference > 0.0 {
            1.0
        } else if difference < 0.0 {
            0.0
        } else {
            1.0
        }
    } else {
        0.5 * (1.0 + difference / difference.hypot(width))
    }
}

fn action_spot<const N: usize>(spot: Jet<N>, action: &CorporateAction) -> Jet<N> {
    // Keep interpolation branches on the primal's division rounding.
    Jet {
        val: corporate_action_spot(spot.val, action),
        ..corporate_action_spot(spot, action)
    }
}

enum Smile<const N: usize = 5> {
    Flat(Jet<N>),
    Svi(ql_vol::AdSviSmile<Jet<N>>),
    Sabr(ql_vol::AdSabrSmile<Jet<N>>),
    Essvi(ql_vol::AdEssviSurface<Jet<N>>, f64),
}

fn vol_seed<const N: usize>(value: f64, derivative: f64) -> Jet<N> {
    let mut value = c(value);
    value.d[1] = derivative;
    value
}

impl<const N: usize> Smile<N> {
    fn prepare(
        smile: &crate::market::EquityVolSmileSource,
        parallel_vega: bool,
        origin: Option<&crate::market::EquityVolSmileSource>,
        shift: f64,
    ) -> Self {
        use crate::market::EquityVolSmileSource;
        let seed = f64::from(parallel_vega);
        // Direction of with_parallel_vol_shift. At a clipping boundary use
        // the admissible upward tangent, not an inactive flat-field bump.
        match smile {
            EquityVolSmileSource::Flat(v) => {
                let active = match origin {
                    Some(EquityVolSmileSource::Flat(v0)) => v0 + shift >= 0.0,
                    _ => true,
                };
                Self::Flat(vol_seed(*v, seed * f64::from(active)))
            }
            EquityVolSmileSource::Svi(s) => Self::Svi(ql_vol::AdSviSmile {
                forward: c(s.forward),
                expiry: c(s.expiry),
                a: vol_seed(
                    s.a,
                    seed * match origin {
                        Some(EquityVolSmileSource::Svi(s0)) => {
                            let atm = s0.vol(s0.forward);
                            let shifted = (atm + shift).max(0.0);
                            let minimum = -s0.b * s0.sigma * (1.0 - s0.rho * s0.rho).sqrt();
                            if s0.a + (shifted * shifted - atm * atm) * s0.expiry >= minimum {
                                2.0 * shifted * s0.expiry
                            } else {
                                0.0
                            }
                        }
                        _ => 2.0 * s.vol(s.forward) * s.expiry,
                    },
                ),
                b: c(s.b),
                rho: c(s.rho),
                m: c(s.m),
                sigma: c(s.sigma),
            }),
            EquityVolSmileSource::Sabr(s) => {
                let atm = s.vol(s.forward);
                Self::Sabr(ql_vol::AdSabrSmile {
                    forward: c(s.forward),
                    expiry: c(s.expiry),
                    alpha: vol_seed(
                        s.alpha,
                        seed * match origin {
                            Some(EquityVolSmileSource::Sabr(s0)) => {
                                let atm0 = s0.vol(s0.forward);
                                if atm0 + shift >= 1e-8 {
                                    s0.alpha / atm0.max(1e-8)
                                } else {
                                    0.0
                                }
                            }
                            _ if atm >= 1e-8 => s.alpha / atm,
                            _ => 0.0,
                        },
                    ),
                    beta: c(s.beta),
                    rho: c(s.rho),
                    nu: c(s.nu),
                })
            }
            EquityVolSmileSource::Essvi { surface, expiry } => Self::Essvi(
                ql_vol::AdEssviSurface {
                    slices: surface
                        .slices
                        .iter()
                        .map(|s| ql_vol::AdEssviSlice {
                            forward: c(s.forward),
                            expiry: c(s.expiry),
                            theta: vol_seed(
                                s.theta,
                                seed * 2.0 * (s.theta / s.expiry).sqrt() * s.expiry,
                            ),
                            rho: c(s.rho),
                            psi: c(s.psi),
                        })
                        .collect(),
                },
                *expiry,
            ),
        }
    }

    fn vol(&self, spot: Jet<N>) -> Jet<N> {
        let spot = spot.max_val(c(1e-8));
        match self {
            Self::Flat(v) => *v,
            Self::Svi(s) => s.vol(spot),
            Self::Sabr(s) => s.vol(spot),
            Self::Essvi(s, expiry) => s.implied_vol(*expiry, spot),
        }
    }
}

pub(crate) struct Model<'a, const N: usize = 5> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub config: &'a AfvPdeConfig,
    pub base_sigma: f64,
    pub effective_spot: f64,
    pub node_local: bool,
    smile: Option<Smile<N>>,
    pub seeds: Option<[[f64; N]; 6]>,
    pub kink: std::cell::Cell<bool>,
    pub kink_lanes: std::cell::Cell<[bool; N]>,
    #[allow(clippy::type_complexity)]
    pub delivery: Option<(&'a [f64], &'a [Jet<N>], &'a [Jet<N>], f64)>,
}

impl<'a, const N: usize> Model<'a, N> {
    fn mark_gap(&self, gap: Jet<N>) {
        let mut lanes = self.kink_lanes.get();
        for (lane, flag) in lanes.iter_mut().enumerate() {
            *flag |= gap.d[lane] != 0.0;
        }
        self.kink_lanes.set(lanes);
        self.kink.set(lanes.iter().any(|&v| v));
    }
    fn maximum_obstacle(&self, a: Jet<N>, b: Jet<N>, width: f64) -> Jet<N> {
        if width <= 0.0
            && (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs().max(b.val.abs()))
            && a.d != b.d
        {
            self.mark_gap(a - b);
        }
        maximum(a, b, width)
    }

    fn minimum_obstacle(&self, a: Jet<N>, b: Jet<N>, width: f64) -> Jet<N> {
        if width <= 0.0
            && (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs().max(b.val.abs()))
            && a.d != b.d
        {
            self.mark_gap(a - b);
        }
        minimum(a, b, width)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        contract: &'a ResolvedConvertibleBond,
        market: &'a ConvertibleMarketSnapshot,
        config: &'a AfvPdeConfig,
        base_sigma: f64,
        effective_spot: f64,
        node_local: bool,
        parallel_smile_vega: bool,
        vega_origin: Option<&ConvertibleMarketSnapshot>,
    ) -> Self {
        Self {
            contract,
            market,
            config,
            base_sigma,
            effective_spot,
            node_local,
            seeds: None,
            delivery: None,
            kink: std::cell::Cell::new(false),
            kink_lanes: std::cell::Cell::new([false; N]),
            smile: market
                .equity_smile
                .as_ref()
                .filter(|_| config.use_volatility_smile)
                .map(|smile| {
                    Smile::prepare(
                        smile,
                        parallel_smile_vega,
                        vega_origin.and_then(|m| m.equity_smile.as_ref()),
                        vega_origin.map_or(0.0, |m| {
                            base_sigma
                                - m.equity_surface
                                    .as_ref()
                                    .map_or(base_sigma, |s| s.flat_volatility)
                        }),
                    )
                }),
        }
    }

    fn seed(&self, value: f64, lane: usize) -> Jet<N> {
        if let Some(seeds) = self.seeds {
            Jet {
                val: value,
                d: seeds[lane],
            }
        } else {
            Jet::variable(value, lane)
        }
    }
    fn spot(&self, spot: f64) -> Jet<N> {
        if self.seeds.is_some() {
            c(spot)
        } else {
            let mut result = c(spot);
            result.d[0] = spot / self.effective_spot;
            result
        }
    }
    fn sigma(&self, spot: Jet<N>) -> Jet<N> {
        let mut sigma = self
            .smile
            .as_ref()
            .map_or_else(|| self.seed(self.base_sigma, 1), |smile| smile.vol(spot));
        if let Some(fx) = self.market.cross_currency
            && fx.floating_fx_parity
        {
            sigma = (sigma * sigma
                + fx.fx_volatility.powi(2)
                + sigma * (2.0 * fx.fx_equity_correlation * fx.fx_volatility))
                .max_val(c(0.0))
                .sqrt();
        }
        if let Some(j) = self.config.jdcev {
            let ratio = bounded(
                spot.max_val(c(1e-12)) / j.reference_spot.max(1e-12),
                1e-4,
                1e4,
            );
            sigma = bounded(
                sigma.max_val(c(0.0)) * ratio.powf(j.cev_exponent),
                0.0,
                j.max_local_volatility,
            );
        }
        sigma
    }
    fn hazard(&self, spot: Jet<N>, hazard: f64) -> Jet<N> {
        let mut h = self.seed(hazard, 3);
        if let Some(j) = self.config.jdcev {
            let ratio = bounded(
                spot.max_val(c(1e-12)) / j.reference_spot.max(1e-12),
                1e-4,
                1e4,
            );
            h = bounded(
                h * ratio.powf(j.hazard_equity_elasticity),
                0.0,
                j.max_local_hazard,
            );
        }
        h
    }
    fn borrow(&self, borrow: f64) -> Jet<N> {
        let mut b = if self.seeds.is_some() {
            self.seed(borrow, 5)
        } else {
            c(borrow)
        };
        if let Some(fx) = self.market.cross_currency
            && !fx.floating_fx_parity
        {
            let volatility = self.seed(self.base_sigma, 1);
            let rate = self.seed(0.0, 2);
            for (lane, derivative) in b.d.iter_mut().enumerate() {
                *derivative +=
                    rate.d[lane] + fx.fx_equity_correlation * fx.fx_volatility * volatility.d[lane];
            }
        }
        b
    }
    fn recovery(&self) -> Jet<N> {
        let spec = &self.contract.spec.spec;
        let base = self
            .market
            .credit_recovery
            .unwrap_or(spec.default_terms.recovery_rate);
        let r = bounded(self.seed(base, 4), 0.0, 1.0);
        crate::resolve::effective_recovery_rate_jet(
            r,
            spec.credit_support.secured || spec.credit_support.guarantor.is_some(),
            spec.credit_support.recovery_rate,
        )
        .0
    }
    fn diluted(&self, ratio: Jet<N>) -> Jet<N> {
        use crate::contract::DilutionMode;
        let Some(terms) = self.config.dilution.as_ref() else {
            return ratio;
        };
        if terms.mode == DilutionMode::Undiluted
            || ratio.val <= 0.0
            || terms.total_issue_units <= 0.0
        {
            return ratio;
        }
        let net =
            (ratio * terms.total_issue_units - terms.treasury_shares.max(0.0)).max_val(c(0.0));
        let fraction = if terms.mode == DilutionMode::CompetitiveStrategic {
            0.5
        } else {
            1.0
        };
        ratio * terms.existing_shares / (net * fraction + terms.existing_shares)
    }

    pub(crate) fn conversion(&self, spot: Jet<N>, ratio: f64) -> (Jet<N>, Jet<N>) {
        if let Some((spots, values, cash, reference_ratio)) = self.delivery {
            let factor = ratio / reference_ratio;
            (
                crate::pide::jet_linear(spots, values, cash[0], spot) * factor,
                crate::pide::jet_linear(spots, cash, cash[0], spot) * factor,
            )
        } else {
            (spot * ratio, c(0.0))
        }
    }

    fn mandatory(&self, spot: Jet<N>, ratio: f64) -> Jet<N> {
        if self.delivery.is_some() {
            return self.conversion(spot, ratio).0;
        }
        let principal = self.contract.state.outstanding_principal.max(0.0);
        let ratio = match self.config.mandatory_terms.as_ref() {
            Some(MandatoryConversionTerms::Percs { cap_price }) => {
                (c(*cap_price) / spot).min_val(c(1.0)) * ratio.max(0.0)
            }
            Some(MandatoryConversionTerms::Decs {
                lower_conversion_price,
                upper_conversion_price,
            }) => {
                if spot.val <= *lower_conversion_price {
                    c(principal / lower_conversion_price.max(1e-12))
                } else if spot.val >= *upper_conversion_price {
                    c(principal / upper_conversion_price.max(1e-12))
                } else {
                    c(principal) / spot
                }
            }
            None => c(ratio),
        };
        self.diluted(ratio) * spot
    }
    pub(super) fn reset_probability(
        &self,
        spot: f64,
        event: &crate::events::ResolvedEvent,
        strike: f64,
    ) -> Result<Jet<N>, CbPricingError> {
        let EventKind::Reset { trigger, .. } = &event.kind else {
            return Ok(c(0.0));
        };
        let t = (event.date - self.contract.valuation_date) as f64 / 365.0;
        let rf = self.seed(
            self.market
                .instantaneous_rate((t - 1.0 / 365.0).max(0.0), t),
            2,
        );
        let carry = rf - self.borrow(self.market.borrow_rate(t)?);
        let spot = self.spot(spot);
        self.activation(
            trigger.as_ref(),
            event,
            event.date,
            spot,
            strike,
            carry,
            self.sigma(spot),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn activation(
        &self,
        trigger: Option<&crate::contract::TriggerRule>,
        event: &crate::events::ResolvedEvent,
        date: Date,
        spot: Jet<N>,
        strike: f64,
        carry: Jet<N>,
        sigma: Jet<N>,
    ) -> Result<Jet<N>, CbPricingError> {
        let Some(rule) = trigger else {
            return Ok(c(1.0));
        };
        let primal = trigger_event_probability_for_event(
            trigger,
            event,
            self.contract,
            date,
            spot.val,
            strike,
            carry.val,
            sigma.val,
            self.config.future_trigger_mode,
            afv_max_trigger_states(self.config),
        )?;
        if self.config.future_trigger_mode != FutureTriggerMode::ExactDiscreteState
            || sigma.val <= 1e-12
        {
            return Ok(c(primal));
        }
        let space = TriggerStateSpace::new(*rule, afv_max_trigger_states(self.config))
            .map_err(|e| CbPricingError::ResourceLimit(format!("trigger state space: {e}")))?;
        let owner = crate::resolve::clause_owner(self.contract, event)?;
        let slot = crate::resolve::clause_counter_slot(self.contract, owner)?;
        let counter = crate::resolve::owning_counter(self.contract, slot)?;
        let (elapsed, reset_seed) =
            crate::resolve::trigger_observation_progress(self.contract, owner, rule, date)?;
        let state = if reset_seed {
            0
        } else {
            space.seed_state(counter)
        };
        if elapsed == 0 {
            return Ok(c(primal));
        }
        let probability = crate::resolve::to_rolling_window_trigger(rule)
            .step_qualifying_probability(spot, c(strike), sigma, carry, c(0.0), 1.0 / 252.0);
        let kept = if elapsed >= rule.window_days {
            0
        } else {
            ((state << elapsed) & (space.state_count - 1)).count_ones() as usize
        };
        let mut dp = vec![c(0.0); elapsed + 1];
        dp[0] = c(1.0);
        for step in 0..elapsed {
            for k in (0..=step).rev() {
                let mass = dp[k];
                dp[k + 1] += mass * probability;
                dp[k] = mass * (c(1.0) - probability);
            }
        }
        let needed = rule.required_days.saturating_sub(kept);
        let mut result = c(primal);
        for mass in dp.iter().skip(needed) {
            for j in 0..N {
                result.d[j] += mass.d[j];
            }
        }
        Ok(result)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project(
        &self,
        mut value: Jet<N>,
        mut bond: Jet<N>,
        spot: Jet<N>,
        date: Option<Date>,
        conversion_date: Date,
        available: bool,
        rf: f64,
        borrow: f64,
        hazard: f64,
        terminal: bool,
        _dividend: f64,
    ) -> Result<(Jet<N>, Jet<N>), CbPricingError> {
        let config = self.config;
        let contract = self.contract;
        let rf = self.seed(rf, 2);
        let borrow = self.borrow(borrow);
        let sigma = self.sigma(spot);
        let hazard = self.hazard(spot, hazard);
        let before = conversion_terms_at(contract, Some(conversion_date), date.is_none());
        let after = conversion_terms_at(contract, Some(conversion_date), true);
        let ratio = self.diluted(c(after.1)).val;
        let events = date.map_or(&[][..], |d| contract.events_on(d));
        if let Some(event) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
            let cash = c(default_settlement(contract, event.date, event.cash_amount));
            return Ok((cash, cash));
        }
        let coupon = crate::resolve::common_due_cash(contract, events);
        if terminal {
            value = value - coupon;
            bond = bond - coupon;
        }
        let mandatory = events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
        let unprojected_residual = value.val;
        let winner = date.and_then(|d| {
            exercise_winner(contract, d, spot.val, after.0, config.future_trigger_mode)
        });
        for event in events {
            if event.kind.is_exercise() && exercise_priority(&event.kind) != winner {
                continue;
            }
            match &event.kind {
                EventKind::Coupon => {}
                EventKind::Redemption => {
                    if !terminal && !crate::resolve::is_common_due_cash(contract, event) {
                        value = value + event.cash_amount;
                        bond = bond + event.cash_amount;
                    }
                }
                EventKind::IssuerCall {
                    price,
                    notice_days,
                    trigger,
                    ..
                } => {
                    let ceiling = if self.delivery.is_some() {
                        if available {
                            self.conversion(spot, ratio).0.max_val(c(*price))
                        } else {
                            c(*price)
                        }
                    } else {
                        effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            available,
                            ratio,
                            spot,
                            rf,
                            borrow,
                            hazard,
                            sigma,
                        )
                    };
                    let activation = self.activation(
                        trigger.as_ref(),
                        event,
                        event.date,
                        spot,
                        after.0,
                        rf - borrow,
                        sigma,
                    )?;
                    if activation.val > 0.0 {
                        let mut called_bond = call_cash_component(
                            value,
                            bond,
                            available,
                            self.conversion(spot, ratio).0,
                            *price,
                            *notice_days,
                            ceiling,
                        );
                        if self.delivery.is_some()
                            && available
                            && self.conversion(spot, ratio).0.val > *price
                            && value.val >= ceiling.val
                        {
                            called_bond = self.conversion(spot, ratio).1;
                        }
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            value = activation
                                * self.minimum_obstacle(value, ceiling, config.smoothing_width)
                                + (c(1.0) - activation) * value;
                            bond = activation * called_bond + (c(1.0) - activation) * bond;
                        } else {
                            value = self.minimum_obstacle(value, ceiling, config.smoothing_width);
                            bond = called_bond;
                        }
                    }
                }
                EventKind::HolderPut { price, trigger, .. } => {
                    let floor = effective_put_floor_with_notice(
                        *price,
                        put_notice_days_on(contract, event.date),
                        rf,
                        hazard,
                    );
                    let activation = self.activation(
                        trigger.as_ref(),
                        event,
                        event.date,
                        spot,
                        after.0,
                        rf - borrow,
                        sigma,
                    )?;
                    if activation.val > 0.0 {
                        let put_bond = put_cash_component(value, bond, floor);
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            value = activation
                                * self.maximum_obstacle(value, floor, config.smoothing_width)
                                + (c(1.0) - activation) * value;
                            bond = activation * put_bond + (c(1.0) - activation) * bond;
                        } else {
                            value = self.maximum_obstacle(value, floor, config.smoothing_width);
                            bond = put_bond;
                        }
                    }
                }
                EventKind::Default => {
                    let recovery = c(default_settlement(contract, event.date, event.cash_amount));
                    value = recovery;
                    bond = recovery;
                }
                EventKind::MandatoryConversion => {
                    value = self.mandatory(spot, after.1);
                    bond = self.conversion(spot, ratio).1;
                }
                EventKind::Dividend | EventKind::CorporateAction(_) => {}
                EventKind::Reset { price, trigger, .. } if *price > 0.0 => {
                    let activation = self.activation(
                        trigger.as_ref(),
                        event,
                        event.date,
                        spot,
                        before.0,
                        rf - borrow,
                        sigma,
                    )?;
                    let transformed = self
                        .conversion(spot, self.diluted(c(after.1 * (after.0 / price))).val)
                        .0;
                    if available && activation.val > 0.0 && transformed.val > value.val {
                        value = activation
                            * self.maximum_obstacle(value, transformed, config.smoothing_width)
                            + (c(1.0) - activation) * value;
                        bond *= c(1.0) - activation;
                    }
                }
                EventKind::MakeWhole => {
                    let years =
                        ((contract.spec.spec.maturity_date - event.date) as f64 / 365.0).max(0.0);
                    let extra = contract
                        .spec
                        .spec
                        .make_whole
                        .as_ref()
                        .map(|r| r.additional_ratio(years))
                        .transpose()?
                        .unwrap_or(0.0);
                    let transformed = self
                        .conversion(spot, self.diluted(c(after.1 + extra)).val)
                        .0
                        + event.cash_amount.max(0.0);
                    if available && transformed.val > value.val {
                        value = self.maximum_obstacle(value, transformed, config.smoothing_width);
                        bond = self.conversion(spot, ratio).1;
                    }
                }
                EventKind::Reset { .. } => {}
            }
        }
        if !terminal && !mandatory && config.mandatory_terms.is_none() && available {
            let conversion = self.conversion(spot, ratio).0;
            if config.smoothing_width == 0.0
                && (unprojected_residual - conversion.val).abs()
                    <= 8.0 * f64::EPSILON * (1.0 + unprojected_residual.abs())
            {
                self.mark_gap(value - conversion);
            }
            if conversion.val > value.val {
                bond = self.conversion(spot, ratio).1;
            }
            value = self.maximum_obstacle(value, conversion, config.smoothing_width);
        }
        value = value + coupon;
        bond = bond + coupon;
        let projected_value = value.max_val(c(0.0));
        if config.smoothing_width == 0.0
            && (value.val - projected_value.val).abs() <= 8.0 * f64::EPSILON
            && value.d != projected_value.d
        {
            self.mark_gap(value - projected_value);
        }
        value = projected_value;
        let projected_bond = bond.max_val(c(0.0));
        if config.smoothing_width == 0.0
            && (bond.val - projected_bond.val).abs() <= 8.0 * f64::EPSILON
            && bond.d != projected_bond.d
        {
            self.mark_gap(bond - projected_bond);
        }
        let bounded_bond = projected_bond.min_val(value);
        if config.smoothing_width == 0.0
            && (projected_bond.val - value.val).abs()
                <= 8.0 * f64::EPSILON * (1.0 + projected_bond.val.abs().max(value.val.abs()))
            && projected_bond.d != value.d
        {
            self.mark_gap(projected_bond - value);
        }
        bond = bounded_bond;
        Ok((value, bond))
    }
}

pub(crate) struct Tangents<const N: usize = 5, const B: usize = 4> {
    pub values: Vec<[f64; N]>,
    // Cash lane j is Jet lane j; B <= N.
    pub bonds: Vec<[f64; B]>,
    rhs_v: Vec<[f64; N]>,
    rhs_b: Vec<[f64; B]>,
    d_prime_v: Vec<[f64; N]>,
    d_prime_b: Vec<[f64; B]>,
    old_v: Vec<[f64; N]>,
    old_b: Vec<[f64; B]>,
    local_coeffs: Vec<Coefficients<N>>,
}
type Coefficients<const N: usize> = (Jet<N>, Jet<N>, Jet<N>, Jet<N>, Jet<N>, Jet<N>);
impl<const N: usize, const B: usize> Tangents<N, B> {
    #[allow(clippy::too_many_arguments)]
    pub fn terminal(
        model: &Model<'_, N>,
        spots: &[f64],
        cash: f64,
        coupon: f64,
        ratio: f64,
        available: bool,
        date: Option<Date>,
        rf: f64,
        borrow: f64,
        hazard: f64,
    ) -> Result<Self, CbPricingError> {
        let mut result = Self {
            values: vec![[0.0; N]; spots.len()],
            bonds: vec![[0.0; B]; spots.len()],
            rhs_v: vec![[0.0; N]; spots.len()],
            rhs_b: vec![[0.0; B]; spots.len()],
            d_prime_v: vec![[0.0; N]; spots.len()],
            d_prime_b: vec![[0.0; B]; spots.len()],
            old_v: vec![[0.0; N]; spots.len()],
            old_b: vec![[0.0; B]; spots.len()],
            local_coeffs: if model.node_local {
                vec![Coefficients::default(); spots.len()]
            } else {
                Vec::new()
            },
        };
        for (i, s) in spots.iter().enumerate() {
            let spot = model.spot(*s);
            let ex_spot = terminal_spot(model.contract, model.market, date, spot);
            let conversion = ex_spot * model.diluted(c(ratio));
            let forced_default = date.and_then(|d| {
                model
                    .contract
                    .events_on(d)
                    .iter()
                    .find(|e| matches!(e.kind, EventKind::Default))
            });
            let (value, bond) = if let Some(event) = forced_default {
                let cash = c(default_settlement(
                    model.contract,
                    event.date,
                    event.cash_amount,
                ));
                (cash, cash)
            } else if model.config.mandatory_terms.is_some() {
                (model.mandatory(ex_spot, ratio) + coupon, c(coupon))
            } else {
                let mandatory = date.is_some_and(|d| {
                    model
                        .contract
                        .events_on(d)
                        .iter()
                        .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
                });
                let residual = cash - coupon;
                if available
                    && !mandatory
                    && model.config.smoothing_width == 0.0
                    && (residual - conversion.val).abs()
                        <= 8.0 * f64::EPSILON * (1.0 + residual.abs())
                {
                    model.mark_gap(conversion - c(residual));
                }
                let value = if available {
                    conversion.max_val(c(residual)) + coupon
                } else {
                    c(cash)
                };
                let bond = c(if available && conversion.val > residual {
                    coupon
                } else {
                    cash
                });
                model.project(
                    value,
                    bond,
                    ex_spot,
                    date,
                    date.unwrap_or(model.contract.spec.spec.maturity_date),
                    available,
                    rf,
                    borrow,
                    hazard,
                    true,
                    0.0,
                )?
            };
            result.values[i] = value.d;
            result.bonds[i] = std::array::from_fn(|j| bond.d[j]);
        }
        Ok(result)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        model: &Model<'_, N>,
        spots: &[f64],
        dx: f64,
        dt: f64,
        theta: f64,
        rf: f64,
        borrow: f64,
        hazard: f64,
        ratio: f64,
        principal: f64,
        values: &[f64],
        bonds: &[f64],
        next: &[f64],
        next_bond: &[f64],
        tri_l: &[f64],
        tri_d: &[f64],
        scratch_c: &[f64],
        _scratch_d: &mut [f64],
        boundary: Option<&AffineBoundary<N>>,
    ) -> Result<(), CbPricingError> {
        let m = spots.len();
        if m == 0
            || self.values.len() != m
            || self.bonds.len() != m
            || self.rhs_v.len() != m
            || self.rhs_b.len() != m
            || self.d_prime_v.len() != m
            || self.d_prime_b.len() != m
            || self.old_v.len() != m
            || self.old_b.len() != m
            || (model.node_local && self.local_coeffs.len() != m)
            || tri_l.len() != m
            || tri_d.len() != m
            || scratch_c.len() != m
            || values.len() != m
            || bonds.len() != m
            || next.len() != m
            || next_bond.len() != m
        {
            return Err(CbPricingError::Solver("tridiagonal dimensions".into()));
        }
        let rf = model.seed(rf, 2);
        let borrow = model.borrow(borrow);
        let equity_loss = model
            .contract
            .spec
            .spec
            .default_terms
            .equity_loss
            .clamp(0.0, 1.0);
        let policy = model.contract.spec.spec.default_terms.policy;
        let cash = model.recovery() * principal;
        let constant_coeffs = if model.node_local {
            None
        } else {
            let spot = model.spot(spots[0]);
            let sigma = model.sigma(spot);
            let hazard = model.hazard(spot, hazard);
            let half_var = sigma * sigma * 0.5;
            let diffusion = half_var / (dx * dx);
            let compensation = if model
                .config
                .jdcev
                .is_some_and(|j| j.compensate_default_drift)
            {
                hazard * equity_loss
            } else {
                c(0.0)
            };
            let mu = rf - borrow + compensation - half_var;
            let advection = mu / (2.0 * dx);
            let peclet_gap = w17_peclet_gap(diffusion, advection);
            let peclet_scale = 1.0 + peclet_gap.val().abs().max(diffusion.val().abs());
            if peclet_gap.val().abs() <= 8.0 * f64::EPSILON * peclet_scale
                && peclet_gap.d.iter().any(|lane| *lane != 0.0)
            {
                model.mark_gap(peclet_gap);
            }
            let (left, right, diag) =
                uniform_log_operator(diffusion, advection, mu / dx, rf, hazard);
            Some((left, right, diag, hazard * cash, hazard * cash, rf + hazard))
        };
        if model.node_local {
            for (i, s) in spots.iter().enumerate() {
                let spot = model.spot(*s);
                let sigma = model.sigma(spot);
                let hazard = model.hazard(spot, hazard);
                let half_var = sigma * sigma * 0.5;
                let diffusion = half_var / (dx * dx);
                let compensation = if model
                    .config
                    .jdcev
                    .is_some_and(|j| j.compensate_default_drift)
                {
                    hazard * equity_loss
                } else {
                    c(0.0)
                };
                let mu = rf - borrow + compensation - half_var;
                let advection = mu / (2.0 * dx);
                let peclet_gap = w17_peclet_gap(diffusion, advection);
                let peclet_scale = 1.0 + peclet_gap.val().abs().max(diffusion.val().abs());
                if peclet_gap.val().abs() <= 8.0 * f64::EPSILON * peclet_scale
                    && peclet_gap.d.iter().any(|lane| *lane != 0.0)
                {
                    model.mark_gap(peclet_gap);
                }
                let (left, right, diag) =
                    uniform_log_operator(diffusion, advection, mu / dx, rf, hazard);
                let equity = spot * (ratio * (1.0 - equity_loss));
                let payoff = if policy == DefaultResolutionPolicy::StockSettlement {
                    equity
                } else {
                    cash.max_val(equity)
                };
                let bond_payoff = if policy == DefaultResolutionPolicy::StockSettlement {
                    c(0.0)
                } else {
                    cash
                };
                self.local_coeffs[i] = (
                    left,
                    right,
                    diag,
                    hazard * payoff,
                    hazard * bond_payoff,
                    rf + hazard,
                );
            }
        }
        self.old_v.copy_from_slice(&self.values);
        self.old_b.copy_from_slice(&self.bonds);
        for i in 0..m {
            let (l, r, d, g, gb, discount) = if model.node_local {
                self.local_coeffs[i]
            } else {
                constant_coeffs.expect("constant AFV coefficients")
            };
            if i == 0 || i + 1 == m {
                if let Some(boundary) = boundary {
                    let (value, bond) = boundary.edge(i != 0);
                    self.rhs_v[i] = value.d;
                    self.rhs_b[i] = std::array::from_fn(|j| bond.d[j]);
                    continue;
                }
                let (_, diagonal, _, weight) = boundary_row(
                    model.config.boundary_policy,
                    i == 0,
                    theta * dt,
                    (1.0 - theta) * dt,
                    discount,
                );
                for j in 0..N {
                    self.rhs_v[i][j] = weight.val * self.old_v[i][j] + weight.d[j] * values[i]
                        - diagonal.d[j] * next[i];
                }
                for j in 0..B {
                    self.rhs_b[i][j] = weight.val * self.old_b[i][j] + weight.d[j] * bonds[i]
                        - diagonal.d[j] * next_bond[i];
                }
            } else {
                let mix_v = [
                    theta * next[i - 1] + (1.0 - theta) * values[i - 1],
                    theta * next[i] + (1.0 - theta) * values[i],
                    theta * next[i + 1] + (1.0 - theta) * values[i + 1],
                ];
                let mix_b = [
                    theta * next_bond[i - 1] + (1.0 - theta) * bonds[i - 1],
                    theta * next_bond[i] + (1.0 - theta) * bonds[i],
                    theta * next_bond[i + 1] + (1.0 - theta) * bonds[i + 1],
                ];
                for j in 0..N {
                    self.rhs_v[i][j] = self.old_v[i][j]
                        + (1.0 - theta)
                            * dt
                            * (l.val * self.old_v[i - 1][j]
                                + d.val * self.old_v[i][j]
                                + r.val * self.old_v[i + 1][j])
                        + dt * (l.d[j] * mix_v[0] + d.d[j] * mix_v[1] + r.d[j] * mix_v[2])
                        + dt * g.d[j];
                }
                for j in 0..B {
                    self.rhs_b[i][j] = self.old_b[i][j]
                        + (1.0 - theta)
                            * dt
                            * (l.val * self.old_b[i - 1][j]
                                + d.val * self.old_b[i][j]
                                + r.val * self.old_b[i + 1][j])
                        + dt * (l.d[j] * mix_b[0] + d.d[j] * mix_b[1] + r.d[j] * mix_b[2])
                        + dt * gb.d[j];
                }
            }
        }
        for j in 0..N {
            self.d_prime_v[0][j] = self.rhs_v[0][j] * tri_d[0];
        }
        for j in 0..B {
            self.d_prime_b[0][j] = self.rhs_b[0][j] * tri_d[0];
        }
        for i in 1..m {
            for j in 0..N {
                self.d_prime_v[i][j] =
                    (self.rhs_v[i][j] - tri_l[i] * self.d_prime_v[i - 1][j]) * tri_d[i];
            }
            for j in 0..B {
                self.d_prime_b[i][j] =
                    (self.rhs_b[i][j] - tri_l[i] * self.d_prime_b[i - 1][j]) * tri_d[i];
            }
        }
        for j in 0..N {
            self.values[m - 1][j] = self.d_prime_v[m - 1][j];
        }
        for j in 0..B {
            self.bonds[m - 1][j] = self.d_prime_b[m - 1][j];
        }
        for i in (0..m - 1).rev() {
            for j in 0..N {
                self.values[i][j] = self.d_prime_v[i][j] - scratch_c[i] * self.values[i + 1][j];
            }
            for j in 0..B {
                self.bonds[i][j] = self.d_prime_b[i][j] - scratch_c[i] * self.bonds[i + 1][j];
            }
        }
        if self
            .values
            .iter()
            .flat_map(|row| row.iter())
            .chain(self.bonds.iter().flat_map(|row| row.iter()))
            .any(|value| !value.is_finite())
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(())
    }
    pub fn corporate_action_jump(
        &mut self,
        model: &Model<'_, N>,
        spots: &[f64],
        action: &CorporateAction,
        values: &[f64],
        bonds: &[f64],
    ) {
        self.pullback(model, spots, values, bonds, |spot| {
            action_spot(spot, action)
        });
    }
    fn pullback(
        &mut self,
        model: &Model<'_, N>,
        spots: &[f64],
        values: &[f64],
        bonds: &[f64],
        target: impl Fn(Jet<N>) -> Jet<N>,
    ) {
        self.old_v.copy_from_slice(&self.values);
        self.old_b.copy_from_slice(&self.bonds);
        for i in 0..spots.len() {
            let target = target(model.spot(spots[i])).max_val(c(0.0));
            if target.val < spots[0] {
                let weight = target / model.spot(spots[0]);
                for j in 0..N {
                    let zero_d = self.old_b[0].get(j).copied().unwrap_or(0.0);
                    self.values[i][j] = (1.0 - weight.val) * zero_d
                        + weight.val * self.old_v[0][j]
                        + weight.d[j] * (values[0] - bonds[0]);
                }
                self.bonds[i] = self.old_b[0];
                continue;
            }
            let (lower, upper) = interpolation_indices(spots, target.val);
            if lower == upper {
                self.values[i] = self.old_v[lower];
                self.bonds[i] = self.old_b[lower];
                continue;
            }
            let weight = (target - model.spot(spots[lower]))
                / (model.spot(spots[upper]) - model.spot(spots[lower]));
            for j in 0..N {
                self.values[i][j] = (1.0 - weight.val) * self.old_v[lower][j]
                    + weight.val * self.old_v[upper][j]
                    + weight.d[j] * (values[upper] - values[lower]);
            }
            for j in 0..B {
                self.bonds[i][j] = (1.0 - weight.val) * self.old_b[lower][j]
                    + weight.val * self.old_b[upper][j]
                    + weight.d[j] * (bonds[upper] - bonds[lower]);
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        model: &Model<'_, N>,
        spots: &[f64],
        values: &[f64],
        bonds: &[f64],
        date: Option<Date>,
        conversion_date: Date,
        available: bool,
        rf: f64,
        borrow: f64,
        hazard: f64,
        dividend: f64,
    ) -> Result<(), CbPricingError> {
        for i in 0..spots.len() {
            let value = Jet {
                val: values[i],
                d: self.values[i],
            };
            let mut bond = c(bonds[i]);
            for j in 0..B {
                bond.d[j] = self.bonds[i][j];
            }
            let (v, b) = model.project(
                value,
                bond,
                model.spot(spots[i]),
                date,
                conversion_date,
                available,
                rf,
                borrow,
                hazard,
                false,
                dividend,
            )?;
            self.values[i] = v.d;
            self.bonds[i] = std::array::from_fn(|j| b.d[j]);
        }
        Ok(())
    }
    pub(super) fn copy_reset_node(&mut self, index: usize, value: &[f64; N], cash: &[f64; B]) {
        self.values[index] = *value;
        self.bonds[index] = *cash;
    }
    pub fn result(&self, mid: usize) -> ([f64; 5], [f64; 4]) {
        (
            std::array::from_fn(|j| self.values[mid][j]),
            std::array::from_fn(|j| self.bonds[mid][j]),
        )
    }
}

impl<const N: usize, const B: usize> Tangents<N, B> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn jump_transport(
        &mut self,
        model: &Model<'_, N>,
        law: &crate::pide::JumpLaw,
        spots: &[f64],
        values: &[f64],
        bonds: &[f64],
        primal_next: &mut [f64],
        primal_bond: &mut [f64],
        dt: f64,
        r: f64,
        q: f64,
        h: f64,
        sigma: f64,
        principal: f64,
    ) -> Result<(), CbPricingError> {
        assert!(
            N == 32 && B == 32,
            "jump transport requires 32 tangent lanes"
        );
        let to_jump = |jet: Jet<N>| Jet::<32> {
            val: jet.val,
            d: std::array::from_fn(|j| jet.d[j]),
        };
        let v: Vec<_> = values
            .iter()
            .zip(&self.values)
            .map(|(&val, d)| Jet::<32> {
                val,
                d: std::array::from_fn(|j| d[j]),
            })
            .collect();
        let b: Vec<_> = bonds
            .iter()
            .zip(&self.bonds)
            .map(|(&val, d)| Jet::<32> {
                val,
                d: std::array::from_fn(|j| d[j]),
            })
            .collect();
        let (next, next_b) = law.transport_jets(
            spots,
            &v,
            &b,
            dt,
            to_jump(model.seed(r, 2)),
            to_jump(model.borrow(q)),
            to_jump(model.hazard(c(0.0), h)),
            to_jump(model.seed(sigma, 1)),
            to_jump(model.recovery() * principal),
        )?;
        for i in 0..spots.len() {
            self.values[i] = std::array::from_fn(|j| next[i].d[j]);
            self.bonds[i] = std::array::from_fn(|j| next_b[i].d[j]);
            primal_next[i] = next[i].val;
            primal_bond[i] = next_b[i].val;
        }
        Ok(())
    }
}

/// Independent affine closures: each edge has a virtual neighbour. Interior
/// time-discretization error must not turn a constant debt boundary into stock.
pub(crate) struct AffineBoundary<const N: usize> {
    spots: [[f64; 2]; 2],
    values: [[Jet<N>; 2]; 2],
    cash: [[Jet<N>; 2]; 2],
}
impl<const N: usize> AffineBoundary<N> {
    pub fn new<const B: usize>(
        spots: &[f64],
        values: &[f64],
        cash: &[f64],
        tangents: Option<&Tangents<N, B>>,
    ) -> Self {
        let mut out = Self {
            spots: [
                [spots[0], spots[1]],
                [spots[spots.len() - 2], spots[spots.len() - 1]],
            ],
            values: [[c(0.0); 2]; 2],
            cash: [[c(0.0); 2]; 2],
        };
        for side in 0..2 {
            out.resync(side, values, cash, tangents);
        }
        out
    }
    /// A boundary pair can straddle a payoff kink even when the edge itself
    /// belongs to an affine branch. Use that admitted branch, not its secant.
    pub fn admit_terminal(
        &mut self,
        model: &Model<'_, N>,
        date: Option<Date>,
        coupon: f64,
        redemption: f64,
        ratio: f64,
        available: bool,
    ) {
        if model.config.dilution.is_some()
            || date.is_some_and(|d| {
                model.contract.events_on(d).iter().any(|e| {
                    !matches!(
                        e.kind,
                        EventKind::Coupon | EventKind::Redemption | EventKind::MandatoryConversion
                    )
                })
            })
            || date.is_some_and(|d| model.market.dividends.iter().any(|x| x.date == d))
        {
            return;
        }
        let forced = date.is_some_and(|d| {
            model
                .contract
                .events_on(d)
                .iter()
                .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
        });
        for side in 0..2 {
            let edge = side;
            let spot = self.spots[side][edge];
            let stock = match model.config.mandatory_terms {
                Some(MandatoryConversionTerms::Percs { cap_price }) => spot < cap_price,
                Some(MandatoryConversionTerms::Decs {
                    lower_conversion_price,
                    upper_conversion_price,
                }) => spot <= lower_conversion_price || spot >= upper_conversion_price,
                None => forced || available && ratio * spot > redemption - coupon,
            };
            self.values[side][1 - edge] = if stock {
                (self.values[side][edge] - coupon) * (self.spots[side][1 - edge] / spot) + coupon
            } else {
                self.values[side][edge]
            };
            self.cash[side][1 - edge] = self.cash[side][edge];
        }
    }
    pub fn resync<const B: usize>(
        &mut self,
        side: usize,
        values: &[f64],
        cash: &[f64],
        tangents: Option<&Tangents<N, B>>,
    ) {
        for j in 0..2 {
            let i = if side == 0 { j } else { values.len() - 2 + j };
            self.values[side][j] = Jet {
                val: values[i],
                d: tangents.map_or([0.0; N], |t| t.values[i]),
            };
            self.cash[side][j] = Jet {
                val: cash[i],
                d: std::array::from_fn(|lane| {
                    tangents
                        .and_then(|t| t.bonds[i].get(lane))
                        .copied()
                        .unwrap_or(0.0)
                }),
            };
        }
    }
    pub fn edge(&self, upper: bool) -> (Jet<N>, Jet<N>) {
        let i = usize::from(upper);
        (self.values[i][i], self.cash[i][i])
    }
    pub fn add_cash(&mut self, amount: f64) {
        for side in 0..2 {
            for i in 0..2 {
                self.values[side][i] += c(amount);
                self.cash[side][i] += c(amount);
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        model: &Model<'_, N>,
        dt: f64,
        rf: f64,
        borrow: f64,
        hazard: f64,
        ratio: f64,
        principal: f64,
    ) {
        let rf = model.seed(rf, 2);
        let borrow = model.borrow(borrow);
        let loss = model.contract.spec.spec.default_terms.equity_loss;
        let stock_settlement = model.contract.spec.spec.default_terms.policy
            == DefaultResolutionPolicy::StockSettlement;
        let compensated = model
            .config
            .jdcev
            .is_some_and(|j| j.compensate_default_drift);
        let cash_recovery = model.recovery() * principal;
        let old = self.values;
        let old_b = self.cash;
        for side in 0..2 {
            for i in 0..2 {
                let spot = model.spot(self.spots[side][i]);
                let h = model.hazard(spot, hazard);
                let stock_rate = borrow + h * (1.0 - if compensated { loss } else { 0.0 });
                let cash_rate = rf + h;
                let equity = spot * (ratio * (1.0 - loss));
                let use_stock =
                    stock_settlement || (model.node_local && equity.val > cash_recovery.val);
                let gs = if use_stock { h * equity } else { c(0.0) };
                let gc = if use_stock { c(0.0) } else { h * cash_recovery };
                let gb = if stock_settlement {
                    c(0.0)
                } else {
                    h * cash_recovery
                };
                let weight = self.spots[side][i] / (self.spots[side][i] - self.spots[side][1 - i]);
                self.values[side][i] = affine_boundary(
                    old[side][i],
                    old[side][1 - i],
                    weight,
                    stock_rate,
                    cash_rate,
                    gs,
                    gc,
                    dt,
                );
                self.cash[side][i] = affine_boundary(
                    old_b[side][i],
                    old_b[side][1 - i],
                    weight,
                    stock_rate,
                    cash_rate,
                    c(0.0),
                    gb,
                    dt,
                );
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AfvPdeIftGreeksReport {
    pub pde_result: AfvPdeResult,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    /// Spatial derivative of this report's vega lane in raw market.spot coordinates.
    /// The public IFT entry point holds any active smile fixed.
    #[serde(default)]
    pub vanna: f64,
    pub rho: f64,
    pub omicron_credit: f64,
    pub upsilon_recovery: f64,
    pub bond_floor_delta: f64,
    pub bond_floor_rho: f64,
    pub bond_floor_omicron: f64,
}

/// Tangents to the discrete AFV equations. Rate and credit sensitivities are
/// per unit parallel shift; delta and gamma are in market.spot coordinates.
/// Vega differentiates the base flat volatility, holding smile parameters fixed.
pub fn price_afv_pde_with_ift_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<AfvPdeIftGreeksReport, CbPricingError> {
    Ok(price_afv_pde_with_ift_seed(contract, market, config, request, false, None, None)?.0)
}

/// Conservative encountered-tie diagnostics, in delta/vega/rate/hazard/recovery order.
/// These flags include off-root cells; false does not certify spatial grid convergence.
pub fn price_afv_pde_with_ift_diagnostics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeIftGreeksReport, [bool; 5]), CbPricingError> {
    let mut ties = [false; 5];
    let (report, _, _) = price_afv_pde_with_ift_seed(
        contract,
        market,
        config,
        request,
        false,
        None,
        Some(&mut ties),
    )?;
    Ok((report, ties))
}

/// Desk/calibration vega shifts the active smile along with the flat backbone.
pub(crate) fn price_afv_pde_with_ift_greeks_and_bond_vega(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeIftGreeksReport, f64, usize), CbPricingError> {
    price_afv_pde_with_ift_seed(contract, market, config, request, true, None, None)
}

/// Calibration derivatives are seeded in the original market's shift coordinates.
/// Callers keep hazard/backbone shifts in their unclipped admissible domain.
pub(crate) fn price_afv_pde_with_ift_from_origin(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    origin: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
) -> Result<(AfvPdeIftGreeksReport, f64, usize), CbPricingError> {
    price_afv_pde_with_ift_seed(contract, market, config, request, true, Some(origin), None)
}

fn price_afv_pde_with_ift_seed(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
    request: &DiagnosticsRequest,
    parallel_smile_vega: bool,
    vega_origin: Option<&ConvertibleMarketSnapshot>,
    diagnostics: Option<&mut [bool; 5]>,
) -> Result<(AfvPdeIftGreeksReport, f64, usize), CbPricingError> {
    let mut solve_count = 0;
    let mut output = IftOutput {
        derivatives: ([0.0; 5], [0.0; 4], 0.0, 0.0),
        encountered_tie_lanes: [false; 5],
        parallel_smile_vega,
        vega_origin,
    };
    let pde_result = price_afv_pde_core(
        contract,
        market,
        config,
        request,
        None,
        None,
        Some(&mut output),
        &mut solve_count,
    )?;
    if let Some(diagnostics) = diagnostics {
        *diagnostics = output.encountered_tie_lanes;
    }
    let (mut v, mut b, mut gamma, vanna) = output.derivatives;
    let spot_multiplier = market.effective_spot() / market.spot;
    v[0] *= spot_multiplier;
    b[0] *= spot_multiplier;
    gamma *= spot_multiplier * spot_multiplier;
    if v.iter()
        .chain(b.iter())
        .chain([&gamma, &vanna])
        .any(|x| !x.is_finite())
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok((
        AfvPdeIftGreeksReport {
            pde_result,
            delta: v[0],
            gamma,
            vega: v[1],
            vanna,
            rho: v[2],
            omicron_credit: v[3],
            upsilon_recovery: v[4],
            bond_floor_delta: b[0],
            bond_floor_rho: b[2],
            bond_floor_omicron: b[3],
        },
        b[1],
        solve_count,
    ))
}
