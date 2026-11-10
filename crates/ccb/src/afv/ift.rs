//! Forward-mode differentiation of local AFV coefficients and projections.
//! Linear-system tangents use the primal factors, not additional PDE solves.
use super::*;
use crate::resolve::corporate_action_spot;
use ql_ad::{Dual, Real};

type Jet = Dual<5>;
fn c(x: f64) -> Jet {
    Jet::from_value(x)
}
fn bounded(x: Jet, lo: f64, hi: f64) -> Jet {
    x.max_val(c(lo)).min_val(c(hi))
}
fn maximum(a: Jet, b: Jet, width: f64) -> Jet {
    let weight = smooth_heaviside_weight(a.val - b.val, width);
    Jet {
        val: smooth_max(a.val, b.val, width),
        d: std::array::from_fn(|j| weight * a.d[j] + (1.0 - weight) * b.d[j]),
    }
}
fn minimum(a: Jet, b: Jet, width: f64) -> Jet {
    -maximum(-a, -b, width)
}
fn smooth_heaviside_weight(difference: f64, width: f64) -> f64 {
    if width <= 0.0 {
        if difference > 0.0 {
            1.0
        } else if difference < 0.0 {
            0.0
        } else {
            0.5
        }
    } else {
        0.5 * (1.0 + difference / difference.hypot(width))
    }
}

fn action_spot(spot: Jet, action: &CorporateAction) -> Jet {
    // Keep interpolation branches on the primal's division rounding.
    Jet {
        val: corporate_action_spot(spot.val, action),
        ..corporate_action_spot(spot, action)
    }
}

enum Smile {
    Flat(Jet),
    Svi(ql_vol::AdSviSmile<Jet>),
    Sabr(ql_vol::AdSabrSmile<Jet>),
    Essvi(ql_vol::AdEssviSurface<Jet>, f64),
}

fn vol_seed(value: f64, derivative: f64) -> Jet {
    let mut value = c(value);
    value.d[1] = derivative;
    value
}

impl Smile {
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

    fn vol(&self, spot: Jet) -> Jet {
        let spot = spot.max_val(c(1e-8));
        match self {
            Self::Flat(v) => *v,
            Self::Svi(s) => s.vol(spot),
            Self::Sabr(s) => s.vol(spot),
            Self::Essvi(s, expiry) => s.implied_vol(*expiry, spot),
        }
    }
}

pub(super) struct Model<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub config: &'a AfvPdeConfig,
    pub base_sigma: f64,
    pub effective_spot: f64,
    pub node_local: bool,
    smile: Option<Smile>,
}

impl<'a> Model<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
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

    fn spot(&self, spot: f64) -> Jet {
        Jet {
            val: spot,
            d: [spot / self.effective_spot, 0.0, 0.0, 0.0, 0.0],
        }
    }
    fn sigma(&self, spot: Jet) -> Jet {
        let mut sigma = self.smile.as_ref().map_or_else(
            || Jet::variable(self.base_sigma, 1),
            |smile| smile.vol(spot),
        );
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
    fn hazard(&self, spot: Jet, hazard: f64) -> Jet {
        let mut h = Jet::variable(hazard, 3);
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
    fn borrow(&self, borrow: f64) -> Jet {
        let mut b = c(borrow);
        if let Some(fx) = self.market.cross_currency
            && !fx.floating_fx_parity
        {
            b.d[1] = fx.fx_equity_correlation * fx.fx_volatility;
            b.d[2] = 1.0;
        }
        b
    }
    fn recovery(&self) -> Jet {
        let spec = &self.contract.spec.spec;
        let base = self
            .market
            .credit_recovery
            .unwrap_or(spec.default_terms.recovery_rate);
        let r = bounded(Jet::variable(base, 4), 0.0, 1.0);
        if spec.credit_support.secured || spec.credit_support.guarantor.is_some() {
            r * 0.75 + 0.25
        } else {
            r
        }
    }
    fn diluted(&self, ratio: Jet) -> Jet {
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

    fn mandatory(&self, spot: Jet, ratio: f64) -> Jet {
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
    fn activation(
        &self,
        trigger: Option<&crate::contract::TriggerRule>,
        date: Date,
        spot: Jet,
        strike: f64,
        carry: Jet,
        sigma: Jet,
    ) -> Jet {
        let Some(rule) = trigger else { return c(1.0) };
        let primal = trigger_event_probability_with_vol(
            trigger,
            self.contract,
            date,
            spot.val,
            strike,
            carry.val,
            sigma.val,
            self.config.future_trigger_mode,
            afv_max_trigger_states(self.config),
        );
        if self.config.future_trigger_mode != FutureTriggerMode::ExactDiscreteState
            || sigma.val <= 1e-12
        {
            return c(primal);
        }
        let Ok(space) = TriggerStateSpace::new(*rule, afv_max_trigger_states(self.config)) else {
            return c(0.0);
        };
        let counter = self
            .contract
            .state
            .trigger_counters
            .iter()
            .find(|counter| counter.rule == *rule);
        let (elapsed, reset_seed) =
            crate::resolve::trigger_observation_progress(self.contract, rule, date);
        let state = if reset_seed {
            0
        } else {
            space.seed_state(counter)
        };
        if elapsed == 0 {
            return c(primal);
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
            for j in 0..5 {
                result.d[j] += mass.d[j];
            }
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        mut value: Jet,
        mut bond: Jet,
        spot: Jet,
        date: Option<Date>,
        conversion_date: Date,
        available: bool,
        rf: f64,
        borrow: f64,
        hazard: f64,
        terminal: bool,
        dividend: f64,
    ) -> Result<(Jet, Jet), CbPricingError> {
        let config = self.config;
        let contract = self.contract;
        let rf = Jet::variable(rf, 2);
        let borrow = self.borrow(borrow);
        let sigma = self.sigma(spot);
        let hazard = self.hazard(spot, hazard);
        let before = conversion_terms_at(contract, Some(conversion_date), date.is_none());
        let after = conversion_terms_at(contract, Some(conversion_date), true);
        let ratio = self.diluted(c(after.1)).val;
        let events = date.map_or(&[][..], |d| contract.events_on(d));
        let winner = date.and_then(|d| {
            exercise_winner(contract, d, spot.val, after.0, config.future_trigger_mode)
        });
        for event in events {
            if event.kind.is_exercise() && exercise_priority(&event.kind) != winner {
                continue;
            }
            match &event.kind {
                EventKind::Coupon | EventKind::Redemption => {
                    if !terminal {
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
                    let ceiling = effective_call_ceiling_with_notice(
                        *price,
                        *notice_days,
                        available,
                        ratio,
                        spot,
                        rf,
                        borrow,
                        hazard,
                        sigma,
                    );
                    let activation = self.activation(
                        trigger.as_ref(),
                        event.date,
                        spot,
                        after.0,
                        rf - borrow,
                        sigma,
                    );
                    if activation.val > 0.0 {
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            available,
                            spot * ratio,
                            *price,
                            *notice_days,
                            ceiling,
                        );
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            value = activation * minimum(value, ceiling, config.smoothing_width)
                                + (c(1.0) - activation) * value;
                            bond = activation * called_bond + (c(1.0) - activation) * bond;
                        } else {
                            value = minimum(value, ceiling, config.smoothing_width);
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
                    let activation =
                        if config.future_trigger_mode == FutureTriggerMode::FrozenTriggerStatus {
                            c(f64::from(put_trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot.val,
                                after.0,
                                config.future_trigger_mode,
                            )))
                        } else {
                            self.activation(
                                trigger.as_ref(),
                                event.date,
                                spot,
                                after.0,
                                rf - borrow,
                                sigma,
                            )
                        };
                    if activation.val > 0.0 {
                        let put_bond = put_cash_component(value, bond, floor);
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            value = activation * maximum(value, floor, config.smoothing_width)
                                + (c(1.0) - activation) * value;
                            bond = activation * put_bond + (c(1.0) - activation) * bond;
                        } else {
                            value = maximum(value, floor, config.smoothing_width);
                            bond = put_bond;
                        }
                    }
                }
                EventKind::Default => {
                    let recovery = c(default_settlement(contract, event.date, event.cash_amount));
                    value = if terminal {
                        recovery
                    } else {
                        maximum(value, recovery, config.smoothing_width)
                    };
                    bond = recovery;
                }
                EventKind::MandatoryConversion => {
                    value = self.mandatory(
                        if terminal {
                            terminal_spot(contract, self.market, date, spot)
                        } else {
                            spot
                        },
                        after.1,
                    );
                    bond = c(0.0);
                }
                EventKind::Dividend => {
                    let amount = if terminal {
                        event.cash_amount
                    } else {
                        dividend.max(event.cash_amount)
                    };
                    let transformed = (spot - amount).max_val(c(0.0)) * ratio;
                    if available && transformed.val > value.val {
                        value = maximum(value, transformed, config.smoothing_width);
                        bond = c(0.0);
                    }
                }
                EventKind::CorporateAction(action) => {
                    let (_, adjusted_ratio) =
                        adjusted_equity_terms(&contract.spec, before.0, before.1, spot.val, action);
                    // Rounded contractual conversion prices are locally constant.
                    let adjusted = action_spot(spot, action);
                    let transformed =
                        adjusted * self.diluted(c(adjusted_ratio)) + event.cash_amount;
                    if available && transformed.val > value.val {
                        value = maximum(value, transformed, config.smoothing_width);
                        bond = c(0.0);
                    }
                }
                EventKind::Reset { price, trigger, .. } if *price > 0.0 => {
                    let activation = if config.future_trigger_mode
                        == FutureTriggerMode::ExactDiscreteState
                        && trigger.is_some()
                    {
                        self.activation(
                            trigger.as_ref(),
                            event.date,
                            spot,
                            before.0,
                            rf - borrow,
                            sigma,
                        )
                    } else {
                        c(f64::from(reset_trigger_is_active(
                            trigger.as_ref(),
                            contract,
                            spot.val,
                            before.0,
                            config.future_trigger_mode,
                        )))
                    };
                    let transformed = spot * self.diluted(c(before.1 * (before.0 / price)));
                    if available && activation.val > 0.0 && transformed.val > value.val {
                        value = activation * maximum(value, transformed, config.smoothing_width)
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
                    let transformed =
                        spot * self.diluted(c(after.1 + extra)) + event.cash_amount.max(0.0);
                    if available && transformed.val > value.val {
                        value = maximum(value, transformed, config.smoothing_width);
                        bond = c(0.0);
                    }
                }
                EventKind::Reset { .. } => {}
            }
        }
        if !terminal && config.mandatory_terms.is_none() && available {
            let remapped = date.is_some_and(|d| d > contract.valuation_date)
                && events
                    .iter()
                    .any(|e| continuation_action(&e.kind).is_some());
            let conversion = spot
                * if remapped {
                    self.diluted(c(before.1)).val
                } else {
                    ratio
                };
            if conversion.val > value.val {
                bond = c(0.0);
            }
            value = maximum(value, conversion, config.smoothing_width);
        }
        value = value.max_val(c(0.0));
        bond = bond.max_val(c(0.0)).min_val(value);
        Ok((value, bond))
    }
}

pub(super) struct Tangents {
    values: Vec<[f64; 5]>,
    bonds: Vec<[f64; 4]>,
    rhs_v: Vec<[f64; 5]>,
    rhs_b: Vec<[f64; 4]>,
    d_prime_v: Vec<[f64; 5]>,
    d_prime_b: Vec<[f64; 4]>,
    old_v: Vec<[f64; 5]>,
    old_b: Vec<[f64; 4]>,
    local_coeffs: Vec<Coefficients>,
}
type Coefficients = (Jet, Jet, Jet, Jet, Jet, Jet);
const BOND_LANES: [usize; 4] = [0, 1, 2, 3];
impl Tangents {
    #[allow(clippy::too_many_arguments)]
    pub fn terminal(
        model: &Model<'_>,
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
            values: vec![[0.0; 5]; spots.len()],
            bonds: vec![[0.0; 4]; spots.len()],
            rhs_v: vec![[0.0; 5]; spots.len()],
            rhs_b: vec![[0.0; 4]; spots.len()],
            d_prime_v: vec![[0.0; 5]; spots.len()],
            d_prime_b: vec![[0.0; 4]; spots.len()],
            old_v: vec![[0.0; 5]; spots.len()],
            old_b: vec![[0.0; 4]; spots.len()],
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
            let (value, bond) = if model.config.mandatory_terms.is_some() {
                (model.mandatory(ex_spot, ratio) + coupon, c(0.0))
            } else {
                let value = if available {
                    conversion.max_val(c(cash))
                } else {
                    c(cash)
                };
                let bond = c(if available && conversion.val > cash {
                    0.0
                } else {
                    cash
                });
                model.project(
                    value,
                    bond,
                    spot,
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
            let (value, bond) = if model.config.mandatory_terms.is_none()
                && available
                && !date.is_some_and(|d| {
                    model.contract.events_on(d).iter().any(|e| {
                        matches!(e.kind, EventKind::MandatoryConversion | EventKind::Default)
                    })
                }) {
                let before =
                    spot * model.diluted(c(conversion_terms_at(model.contract, date, false).1));
                if before.val > value.val {
                    (before, c(0.0))
                } else {
                    (value, bond)
                }
            } else {
                (value, bond)
            };
            result.values[i] = value.d;
            result.bonds[i] = BOND_LANES.map(|j| bond.d[j]);
        }
        Ok(result)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        model: &Model<'_>,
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
        let rf = Jet::variable(rf, 2);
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
                if i == 0 && model.config.boundary_policy == AfvBoundaryPolicy::Asymptotic {
                    let decay = (-discount * dt).exp();
                    let (annuity, derivative) = recovery_annuity(discount.val, dt);
                    let annuity = Jet {
                        val: annuity,
                        d: discount.d.map(|x| x * derivative),
                    };
                    let source = g * annuity;
                    let bond_source = gb * annuity;
                    for j in 0..5 {
                        self.rhs_v[i][j] =
                            decay.val * self.old_v[i][j] + decay.d[j] * values[i] + source.d[j];
                    }
                    for (j, lane) in BOND_LANES.iter().copied().enumerate() {
                        self.rhs_b[i][j] = decay.val * self.old_b[i][j]
                            + decay.d[lane] * bonds[i]
                            + bond_source.d[lane];
                    }
                    continue;
                }
                let (_, diagonal, _, weight) = boundary_row(
                    model.config.boundary_policy,
                    i == 0,
                    theta * dt,
                    (1.0 - theta) * dt,
                    discount,
                );
                for j in 0..5 {
                    self.rhs_v[i][j] = weight.val * self.old_v[i][j] + weight.d[j] * values[i]
                        - diagonal.d[j] * next[i];
                }
                for (j, lane) in BOND_LANES.iter().copied().enumerate() {
                    self.rhs_b[i][j] = weight.val * self.old_b[i][j] + weight.d[lane] * bonds[i]
                        - diagonal.d[lane] * next_bond[i];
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
                for j in 0..5 {
                    self.rhs_v[i][j] = self.old_v[i][j]
                        + (1.0 - theta)
                            * dt
                            * (l.val * self.old_v[i - 1][j]
                                + d.val * self.old_v[i][j]
                                + r.val * self.old_v[i + 1][j])
                        + dt * (l.d[j] * mix_v[0] + d.d[j] * mix_v[1] + r.d[j] * mix_v[2])
                        + dt * g.d[j];
                }
                for (j, lane) in BOND_LANES.iter().copied().enumerate() {
                    self.rhs_b[i][j] = self.old_b[i][j]
                        + (1.0 - theta)
                            * dt
                            * (l.val * self.old_b[i - 1][j]
                                + d.val * self.old_b[i][j]
                                + r.val * self.old_b[i + 1][j])
                        + dt * (l.d[lane] * mix_b[0] + d.d[lane] * mix_b[1] + r.d[lane] * mix_b[2])
                        + dt * gb.d[lane];
                }
            }
        }
        for j in 0..5 {
            self.d_prime_v[0][j] = self.rhs_v[0][j] * tri_d[0];
        }
        for j in 0..4 {
            self.d_prime_b[0][j] = self.rhs_b[0][j] * tri_d[0];
        }
        for i in 1..m {
            for j in 0..5 {
                self.d_prime_v[i][j] =
                    (self.rhs_v[i][j] - tri_l[i] * self.d_prime_v[i - 1][j]) * tri_d[i];
            }
            for j in 0..4 {
                self.d_prime_b[i][j] =
                    (self.rhs_b[i][j] - tri_l[i] * self.d_prime_b[i - 1][j]) * tri_d[i];
            }
        }
        for j in 0..5 {
            self.values[m - 1][j] = self.d_prime_v[m - 1][j];
        }
        for j in 0..4 {
            self.bonds[m - 1][j] = self.d_prime_b[m - 1][j];
        }
        for i in (0..m - 1).rev() {
            for j in 0..5 {
                self.values[i][j] = self.d_prime_v[i][j] - scratch_c[i] * self.values[i + 1][j];
            }
            for j in 0..4 {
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
    pub fn jump(
        &mut self,
        model: &Model<'_>,
        spots: &[f64],
        amount: f64,
        values: &[f64],
        bonds: &[f64],
    ) {
        self.pullback(model, spots, values, bonds, |spot| spot - amount);
    }
    pub fn corporate_action_jump(
        &mut self,
        model: &Model<'_>,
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
        model: &Model<'_>,
        spots: &[f64],
        values: &[f64],
        bonds: &[f64],
        target: impl Fn(Jet) -> Jet,
    ) {
        self.old_v.copy_from_slice(&self.values);
        self.old_b.copy_from_slice(&self.bonds);
        for i in 0..spots.len() {
            let target = target(model.spot(spots[i])).max_val(c(0.0));
            if target.val < spots[0] {
                let weight = target / model.spot(spots[0]);
                for j in 0..5 {
                    let zero_d = BOND_LANES
                        .iter()
                        .position(|lane| *lane == j)
                        .map_or(0.0, |lane| self.old_b[0][lane]);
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
            for j in 0..5 {
                self.values[i][j] = (1.0 - weight.val) * self.old_v[lower][j]
                    + weight.val * self.old_v[upper][j]
                    + weight.d[j] * (values[upper] - values[lower]);
            }
            for (j, lane) in BOND_LANES.iter().enumerate() {
                self.bonds[i][j] = (1.0 - weight.val) * self.old_b[lower][j]
                    + weight.val * self.old_b[upper][j]
                    + weight.d[*lane] * (bonds[upper] - bonds[lower]);
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &mut self,
        model: &Model<'_>,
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
            for (j, lane) in BOND_LANES.iter().enumerate() {
                bond.d[*lane] = self.bonds[i][j];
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
            self.bonds[i] = BOND_LANES.map(|j| b.d[j]);
        }
        Ok(())
    }
    pub fn result(&self, mid: usize) -> ([f64; 5], [f64; 4]) {
        (self.values[mid], self.bonds[mid])
    }
}
