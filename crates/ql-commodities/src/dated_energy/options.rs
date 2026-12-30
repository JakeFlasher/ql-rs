//! Dated commodity Average Price Options (`DatedEnergyAveragePriceOption`) and
//! Calendar / Crack / Spark Spread Strip Options (`DatedEnergySpreadStripOption`) over
//! [`EnergyMarket`], [`DatedCommodityPrices`], and [`StandardCommodityUnit`].

use super::{
    EnergyError, EnergyFxQuery, EnergyFxTiming, EnergyFxUse, EnergyIndex, EnergyLegMarket,
    EnergyObservation, EnergyPriceSource, StandardCommodityUnit, convert_price, exchange_rate,
    market::label, normalize_observations,
};
use crate::apo_moments::{
    centered_covariance, in_units, log_covariance, match_lognormal, quoted_vols, term_covariance,
    vol_unit, weighted_variance,
};
use crate::apo_spread_and_swaption::black_std;
use crate::spreads::{kirk_deviation, kirk_residual, spread_gap};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::{CashflowDiscount, SwapValuationDates};
use ql_instruments::OptionType;
use ql_time::{Date, DayCounter};

/// Explicit physical unit bridge extending [`StandardCommodityUnit`] same-dimension conversions
/// with contracted mass-volume density (`kg/L`, `bbl/MT`, API gravity) or thermal/calorific
/// heat-rate conversions (`MMBtu/MWh`, `BOE`, `t/MWh`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CommodityPhysicalBridge {
    /// Pure exact like-dimension scaling via [`StandardCommodityUnit`].
    #[default]
    SameDimension,
    /// Contracted mass-per-volume density in kilograms per litre (`> 0`).
    DensityKgPerLitre(f64),
    /// Contracted thermal / calorific conversion: `fuel_per_output` units of `fuel_unit`
    /// correspond to `1.0` unit of `output_unit` (e.g. `7.5 MmbtuIt` per `1 MegawattHour`).
    HeatRate {
        fuel_unit: StandardCommodityUnit,
        output_unit: StandardCommodityUnit,
        fuel_per_output: f64,
    },
}

impl CommodityPhysicalBridge {
    /// Construct a mass-volume density bridge from barrels per metric tonne (`> 0`, e.g. `7.33` Brent, `7.45` Gasoil).
    pub fn barrels_per_metric_tonne(bbl_per_mt: f64) -> Result<Self, EnergyError> {
        if !bbl_per_mt.is_finite() || bbl_per_mt <= 0.0 {
            return Err(EnergyError::InvalidTerms);
        }
        let litres_per_bbl = StandardCommodityUnit::Native(super::EnergyUnit::Barrel)
            .units_in(StandardCommodityUnit::Native(super::EnergyUnit::Litre))?;
        let litres_per_mt = bbl_per_mt * litres_per_bbl;
        let bridge = Self::DensityKgPerLitre(if litres_per_mt.is_finite() {
            1_000. / litres_per_mt
        } else {
            (1_000. / litres_per_bbl) / bbl_per_mt
        });
        bridge.validate()?;
        Ok(bridge)
    }

    /// Construct a mass-volume density bridge from petroleum API gravity (`SG = 141.5 / (131.5 + API)`, water `0.999016 kg/L` at 60F).
    pub fn api_gravity(api: f64) -> Result<Self, EnergyError> {
        if !api.is_finite() || api <= -131.5 {
            return Err(EnergyError::InvalidTerms);
        }
        let sg = 141.5 / (131.5 + api);
        Ok(Self::DensityKgPerLitre(sg * 0.999_016))
    }

    /// Construct a thermal heat-rate bridge (`fuel_per_output > 0` across distinct sub-dimensions).
    pub fn heat_rate(
        fuel_unit: StandardCommodityUnit,
        output_unit: StandardCommodityUnit,
        fuel_per_output: f64,
    ) -> Result<Self, EnergyError> {
        let bridge = Self::HeatRate {
            fuel_unit,
            output_unit,
            fuel_per_output,
        };
        bridge.validate()?;
        Ok(bridge)
    }

    pub fn validate(self) -> Result<(), EnergyError> {
        match self {
            Self::SameDimension => Ok(()),
            Self::DensityKgPerLitre(rho) => {
                if !rho.is_finite() || rho <= 0.0 {
                    Err(EnergyError::InvalidTerms)
                } else {
                    Ok(())
                }
            }
            Self::HeatRate {
                fuel_unit,
                output_unit,
                fuel_per_output,
            } => {
                if !fuel_per_output.is_finite()
                    || fuel_per_output <= 0.0
                    || heat_subdim(fuel_unit) == heat_subdim(output_unit)
                {
                    Err(EnergyError::InvalidTerms)
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Number of `target` physical units equivalent to `1.0` `source` physical unit.
    pub fn units_in(
        self,
        source: StandardCommodityUnit,
        target: StandardCommodityUnit,
    ) -> Result<f64, EnergyError> {
        self.validate()?;
        if let Self::HeatRate {
            fuel_unit,
            output_unit,
            fuel_per_output,
        } = self
        {
            let (sd_src, sd_tgt) = (heat_subdim(source), heat_subdim(target));
            let (sd_fuel, sd_out) = (heat_subdim(fuel_unit), heat_subdim(output_unit));
            if (sd_src, sd_tgt) == (sd_fuel, sd_out) {
                let to_fuel = source.units_in(fuel_unit)?;
                let from_out = output_unit.units_in(target)?;
                return bridge_units(to_fuel, from_out, |x| x / fuel_per_output);
            }
            if (sd_src, sd_tgt) == (sd_out, sd_fuel) {
                let to_out = source.units_in(output_unit)?;
                let from_fuel = fuel_unit.units_in(target)?;
                return bridge_units(to_out, from_fuel, |x| x * fuel_per_output);
            }
            if sd_src == sd_tgt {
                return source.units_in(target);
            }
            return Err(EnergyError::IncompatibleUnits);
        }
        if let Ok(same) = source.units_in(target) {
            return Ok(same);
        }
        match self {
            Self::SameDimension | Self::HeatRate { .. } => Err(EnergyError::IncompatibleUnits),
            Self::DensityKgPerLitre(rho) => {
                let litre = StandardCommodityUnit::Native(super::EnergyUnit::Litre);
                let kg = StandardCommodityUnit::Kilogram;
                if let (Ok(to_l), Ok(from_kg)) = (source.units_in(litre), kg.units_in(target)) {
                    return bridge_units(to_l, from_kg, |x| x * rho);
                }
                if let (Ok(to_kg), Ok(from_l)) = (source.units_in(kg), litre.units_in(target)) {
                    return bridge_units(to_kg, from_l, |x| x / rho);
                }
                Err(EnergyError::IncompatibleUnits)
            }
        }
    }

    /// Multiplier turning a money quote per `quoted_unit` into a money quote per `period_unit` (no FX).
    pub fn price_factor_in(
        self,
        quoted_unit: StandardCommodityUnit,
        period_unit: StandardCommodityUnit,
    ) -> Result<f64, EnergyError> {
        self.units_in(period_unit, quoted_unit)
    }
}

fn bridge_units(
    source: f64,
    target: f64,
    convert: impl Fn(f64) -> f64,
) -> Result<f64, EnergyError> {
    let intermediate = convert(source);
    // Apply the target scale first if the intermediate quantity is out of range.
    let result = if intermediate.is_normal() {
        intermediate * target
    } else {
        convert(source * target)
    };
    (result.is_finite() && result > 0.)
        .then_some(result)
        .ok_or(EnergyError::InvalidValue)
}

#[inline]
fn heat_subdim(unit: StandardCommodityUnit) -> u8 {
    match unit {
        StandardCommodityUnit::Native(
            super::EnergyUnit::Barrel | super::EnergyUnit::UsGallon | super::EnergyUnit::Litre,
        )
        | StandardCommodityUnit::ThousandBarrels
        | StandardCommodityUnit::Kilolitre
        | StandardCommodityUnit::TokyoKilolitre => 0,
        StandardCommodityUnit::Native(super::EnergyUnit::MetricTonne)
        | StandardCommodityUnit::Kilogram
        | StandardCommodityUnit::Gram
        | StandardCommodityUnit::Pound
        | StandardCommodityUnit::ShortTon
        | StandardCommodityUnit::LongTon
        | StandardCommodityUnit::TroyOunce => 1,
        StandardCommodityUnit::Native(
            super::EnergyUnit::MegawattHour | super::EnergyUnit::KilowattHour,
        ) => 2,
        StandardCommodityUnit::MmbtuIt | StandardCommodityUnit::UsTherm => 3,
    }
}

/// Valuation model for [`DatedEnergyAveragePriceOption`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnergyApoModel<T: Real = f64> {
    /// Two-moment lognormal matching (`QuantLib::TurnbullWakemanAsianEngine`).
    TurnbullWakeman { decorrelation_decay: T },
    /// Vorst (1992) conditioning / mean-adjusted geometric-average lognormal approximation.
    Vorst { decorrelation_decay: T },
    /// Exact 3-moment `(M1, M2, M3)` Wilkinson / Curran–Brigo shifted-lognormal matching via Cardano's root.
    ExactMomentMatchedShiftedLognormal { decorrelation_decay: T },
    /// Exact Gaussian / Bachelier average-price option (supports signed/negative energy prices).
    Bachelier { decorrelation_decay: T },
}

impl<T: Real> EnergyApoModel<T> {
    pub fn turnbull_wakeman() -> Self {
        Self::TurnbullWakeman {
            decorrelation_decay: T::zero(),
        }
    }

    pub fn vorst() -> Self {
        Self::Vorst {
            decorrelation_decay: T::zero(),
        }
    }

    pub fn exact_moment_matched_lognormal() -> Self {
        Self::ExactMomentMatchedShiftedLognormal {
            decorrelation_decay: T::zero(),
        }
    }

    pub fn bachelier() -> Self {
        Self::Bachelier {
            decorrelation_decay: T::zero(),
        }
    }

    fn validate(self) -> Result<(T, bool), EnergyError> {
        let (beta, is_normal) = match self {
            Self::TurnbullWakeman {
                decorrelation_decay,
            }
            | Self::Vorst {
                decorrelation_decay,
            }
            | Self::ExactMomentMatchedShiftedLognormal {
                decorrelation_decay,
            } => (decorrelation_decay, false),
            Self::Bachelier {
                decorrelation_decay,
            } => (decorrelation_decay, true),
        };
        if !beta.all_lanes_finite() || beta.val() < 0.0 {
            return Err(EnergyError::InvalidTerms);
        }
        Ok((beta, is_normal))
    }
}

/// Money quote with arbitrary [`StandardCommodityUnit`] and currency.
#[derive(Clone, Debug, PartialEq)]
pub struct CommodityMoneyQuote<T: Real = f64> {
    pub amount: T,
    pub currency: String,
    pub unit: StandardCommodityUnit,
}

impl<T: Real> CommodityMoneyQuote<T> {
    pub fn new(
        amount: T,
        currency: impl Into<String>,
        unit: impl Into<StandardCommodityUnit>,
    ) -> Result<Self, EnergyError> {
        let currency = currency.into();
        if !label(&currency) || !amount.all_lanes_finite() {
            return Err(EnergyError::InvalidTerms);
        }
        Ok(Self {
            amount,
            currency,
            unit: unit.into(),
        })
    }
}

/// One settlement period of a [`DatedEnergyAveragePriceOption`].
#[derive(Clone, Debug)]
pub struct DatedEnergyApoPeriod<T: Real = f64> {
    pub start: Date,
    pub end: Date,
    pub payment_date: Date,
    pub quantity: f64,
    pub quantity_unit: StandardCommodityUnit,
    pub observations: Vec<EnergyObservation>,
    pub strike: CommodityMoneyQuote<T>,
    pub option_type: OptionType,
}

/// Per-period valuation details of [`DatedEnergyAveragePriceOption`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedEnergyApoPeriodValue<T: Real = f64> {
    pub period: usize,
    pub payment_date: Date,
    pub realized_count: usize,
    pub future_count: usize,
    /// Weighted prefix average already locked in by historical fixings (`0` when unseasoned).
    pub realized_prefix_average: T,
    /// Expected weighted average of the remaining future observations (`0` when 100% seasoned).
    pub future_expected_average: T,
    /// Total expected full-period average `realized_prefix_average + future_expected_average`.
    pub total_expected_average: T,
    /// Converted strike in `payment_currency` per `quantity_unit`.
    pub converted_strike: T,
    /// Effective remaining strike `converted_strike - realized_prefix_average`.
    pub effective_strike: T,
    pub local_pv: T,
    pub reporting_pv: T,
}

/// Aggregate result of [`DatedEnergyAveragePriceOption::price`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedEnergyApoValue<T: Real = f64> {
    pub npv: T,
    pub periods: Vec<DatedEnergyApoPeriodValue<T>>,
}

/// Dated single- or multi-period Commodity Average Price Option (`APO` / Asian commodity option).
#[derive(Clone, Debug)]
pub struct DatedEnergyAveragePriceOption<T: Real = f64> {
    pub index: EnergyIndex,
    pub basis: Option<CommodityMoneyQuote<T>>,
    pub payment_currency: String,
    pub price_fx: EnergyFxTiming,
    pub physical_bridge: CommodityPhysicalBridge,
    pub strike_bridge: CommodityPhysicalBridge,
    periods: Vec<DatedEnergyApoPeriod<T>>,
}

fn fixing_time(clock: &DayCounter, reference: Date, fixing: Date) -> Result<f64, EnergyError> {
    let time = ql_curves::curve_time(clock, reference, fixing);
    (fixing >= reference && time.is_finite() && time >= 0.)
        .then_some(time)
        .ok_or(EnergyError::InvalidTerms)
}

impl<T: Real> DatedEnergyAveragePriceOption<T> {
    pub fn new(
        index: EnergyIndex,
        basis: Option<CommodityMoneyQuote<T>>,
        payment_currency: impl Into<String>,
        price_fx: EnergyFxTiming,
        physical_bridge: CommodityPhysicalBridge,
        strike_bridge: CommodityPhysicalBridge,
        mut periods: Vec<DatedEnergyApoPeriod<T>>,
    ) -> Result<Self, EnergyError> {
        let payment_currency = payment_currency.into();
        if !label(&payment_currency) || periods.is_empty() {
            return Err(EnergyError::InvalidTerms);
        }
        physical_bridge.validate()?;
        strike_bridge.validate()?;
        if let Some(b) = &basis
            && (!label(&b.currency) || !b.amount.all_lanes_finite())
        {
            return Err(EnergyError::InvalidTerms);
        }
        for p in &mut periods {
            if p.start > p.end
                || !p.quantity.is_finite()
                || p.quantity <= 0.0
                || !label(&p.strike.currency)
                || !p.strike.amount.all_lanes_finite()
            {
                return Err(EnergyError::InvalidTerms);
            }
            normalize_observations(p.start, p.end, p.payment_date, &mut p.observations)?;
            physical_bridge.price_factor_in(index.unit().into(), p.quantity_unit)?;
            if let Some(b) = &basis {
                physical_bridge.price_factor_in(b.unit, p.quantity_unit)?;
            }
            strike_bridge.price_factor_in(p.strike.unit, p.quantity_unit)?;
        }
        Ok(Self {
            index,
            basis,
            payment_currency,
            price_fx,
            physical_bridge,
            strike_bridge,
            periods,
        })
    }

    pub fn periods(&self) -> &[DatedEnergyApoPeriod<T>] {
        &self.periods
    }

    /// Price all entitled APO periods into `report_currency` at `dates.npv_date`.
    ///
    /// `volatility` supplies the annualized volatility (Black lognormal vol for lognormal models,
    /// normal price vol in `payment_currency / quantity_unit` for `Bachelier`) at `(fixing_date, t_fix, forward_price)`.
    #[allow(clippy::too_many_arguments)]
    pub fn price(
        &self,
        as_of: Date,
        report_currency: &str,
        leg_market: &EnergyLegMarket<'_, T>,
        dates: SwapValuationDates,
        vol_reference: Date,
        vol_clock: &DayCounter,
        model: EnergyApoModel<T>,
        mut volatility: impl FnMut(Date, f64, T) -> Result<T, EnergyError>,
        mut fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T, EnergyError>,
    ) -> Result<DatedEnergyApoValue<T>, EnergyError> {
        TapeScope::rollback_on_err(|| {
            if dates.settlement < as_of
                || !label(report_currency)
                || self.payment_currency != leg_market.discount_currency
                || !dates.valid(as_of, leg_market.discount.reference_date())
            {
                return Err(EnergyError::InvalidTerms);
            }
            let (beta, is_normal) = model.validate()?;
            let disc = CashflowDiscount::new(
                leg_market.discount,
                leg_market.discount_clock,
                dates.npv_date,
            )?;
            let mut rate = |from: &str, to: &str, d: Date, purpose: EnergyFxUse| {
                exchange_rate(&mut fx, from, to, d, purpose)
            };

            let mut total_npv = T::zero();
            let mut period_vals = Vec::new();

            for (p_idx, p) in self.periods.iter().enumerate() {
                if !dates.entitled(p.payment_date) {
                    continue;
                }
                let idx_mkt = leg_market
                    .index
                    .as_ref()
                    .ok_or(EnergyError::MissingMarket)?;
                let df = disc.at(p.payment_date)?;
                let idx_unit_factor = self
                    .physical_bridge
                    .price_factor_in(self.index.unit().into(), p.quantity_unit)?;
                let strike_unit_factor = self
                    .strike_bridge
                    .price_factor_in(p.strike.unit, p.quantity_unit)?;
                let (strike_fx_date, strike_fx_use) =
                    self.price_fx.resolve(as_of, p.end, p.payment_date);
                let strike_fx = rate(
                    &p.strike.currency,
                    &self.payment_currency,
                    strike_fx_date,
                    strike_fx_use,
                )?;
                let k_conv = convert_price(p.strike.amount, strike_fx, strike_unit_factor);

                let mut realized_avg = T::zero();
                let mut realized_count = 0usize;
                let mut future_count = 0usize;
                let mut future_avg = T::zero();
                let mut immediate = T::zero();
                let mut future_fwds: Vec<T> = Vec::new();
                let mut future_weights: Vec<f64> = Vec::new();
                let mut future_times: Vec<f64> = Vec::new();
                let mut future_vols: Vec<T> = Vec::new();
                // Net each observation against the converted strike before
                // rounding the published and projected subtotals.
                let mut gap_terms = Vec::new();

                for o in &p.observations {
                    if o.weight == 0.0 {
                        continue;
                    }
                    let (fx_date, fx_use) =
                        self.price_fx.resolve(as_of, o.fixing_date, p.payment_date);
                    let (raw_px, src) = idx_mkt.price(&self.index, o.fixing_date, as_of)?;
                    let ex = rate(
                        self.index.currency(),
                        &self.payment_currency,
                        fx_date,
                        fx_use,
                    )?;
                    let weight = Wide::from_f64(o.weight);
                    gap_terms.push((weight * idx_unit_factor, [raw_px, ex]));
                    gap_terms.push((-weight * strike_unit_factor, [p.strike.amount, strike_fx]));
                    let mut conv_px = convert_price(raw_px, ex, idx_unit_factor);
                    if let Some(b) = &self.basis {
                        let bf = self
                            .physical_bridge
                            .price_factor_in(b.unit, p.quantity_unit)?;
                        let bex = rate(&b.currency, &self.payment_currency, fx_date, fx_use)?;
                        gap_terms.push((weight * bf, [b.amount, bex]));
                        conv_px += convert_price(b.amount, bex, bf);
                    }
                    if !conv_px.all_lanes_finite() {
                        return Err(EnergyError::InvalidValue);
                    }

                    match src {
                        EnergyPriceSource::Known | EnergyPriceSource::Fixed => {
                            realized_avg += conv_px * o.weight;
                            realized_count += 1;
                        }
                        EnergyPriceSource::Forecast => {
                            future_count += 1;
                            let weighted = conv_px * o.weight;
                            future_avg += weighted;
                            let t_fix = fixing_time(vol_clock, vol_reference, o.fixing_date)?;
                            // A forecast at the model origin retains its forward risk,
                            // but shifts the strike like a known fixing.
                            if t_fix == 0. {
                                immediate += weighted;
                                continue;
                            }
                            if !is_normal && conv_px.val() <= 0.0 {
                                return Err(EnergyError::InvalidPrice);
                            }
                            let vol = volatility(o.fixing_date, t_fix, conv_px)?;
                            if !vol.all_lanes_finite() || vol.val() < 0.0 {
                                return Err(EnergyError::InvalidTerms);
                            }
                            future_fwds.push(conv_px);
                            future_weights.push(o.weight);
                            future_times.push(t_fix);
                            future_vols.push(vol);
                        }
                    }
                }

                let k_eff = k_conv - realized_avg;
                let gap = T::sum_products(&gap_terms);
                let unit_option_undisc = if future_fwds.is_empty() {
                    vanilla_intrinsic(p.option_type, gap)
                } else {
                    let live_avg = if future_count == future_fwds.len() {
                        future_avg
                    } else {
                        future_fwds
                            .iter()
                            .zip(&future_weights)
                            .fold(T::zero(), |acc, (&f, &w)| acc + f * w)
                    };
                    price_apo_future_slice(
                        p.option_type,
                        k_eff - immediate,
                        live_avg,
                        gap,
                        &future_fwds,
                        &future_weights,
                        &future_times,
                        &future_vols,
                        beta,
                        model,
                    )?
                };

                let local_pv = unit_option_undisc * df * p.quantity;
                let rep_fx = rate(
                    &self.payment_currency,
                    report_currency,
                    dates.npv_date,
                    EnergyFxUse::Reporting,
                )?;
                let reporting_pv = local_pv * rep_fx;
                if ![
                    realized_avg,
                    future_avg,
                    k_conv,
                    k_eff,
                    local_pv,
                    reporting_pv,
                ]
                .iter()
                .all(|x| x.all_lanes_finite())
                {
                    return Err(EnergyError::InvalidValue);
                }

                total_npv += reporting_pv;
                period_vals.push(DatedEnergyApoPeriodValue {
                    period: p_idx,
                    payment_date: p.payment_date,
                    realized_count,
                    future_count,
                    realized_prefix_average: realized_avg,
                    future_expected_average: future_avg,
                    total_expected_average: realized_avg + future_avg,
                    converted_strike: k_conv,
                    effective_strike: k_eff,
                    local_pv,
                    reporting_pv,
                });
            }

            if !total_npv.all_lanes_finite() {
                return Err(EnergyError::InvalidValue);
            }
            Ok(DatedEnergyApoValue {
                npv: total_npv,
                periods: period_vals,
            })
        })
    }
}

#[inline]
fn vanilla_intrinsic<T: Real>(option_type: OptionType, forward_minus_strike: T) -> T {
    match option_type {
        OptionType::Call => forward_minus_strike.max_val(T::zero()),
        OptionType::Put => (-forward_minus_strike).max_val(T::zero()),
    }
}

#[inline]
fn bachelier_undiscounted<T: Real>(
    option_type: OptionType,
    forward: T,
    strike: T,
    std_dev: T,
) -> T {
    if std_dev.val() <= 0. {
        return vanilla_intrinsic(option_type, forward - strike);
    }
    ql_vol::bachelier_price(
        forward,
        strike,
        std_dev,
        T::one(),
        T::one(),
        option_type.is_call(),
    )
}

#[allow(clippy::too_many_arguments)]
fn price_apo_future_slice<T: Real>(
    option_type: OptionType,
    k_eff: T,
    m1: T,
    gap: T,
    fwds: &[T],
    weights: &[f64],
    times: &[f64],
    vols: &[T],
    beta: T,
    model: EnergyApoModel<T>,
) -> Result<T, EnergyError> {
    let n = fwds.len();
    if !matches!(model, EnergyApoModel::Bachelier { .. }) && k_eff.val() <= 0. {
        return Ok(if option_type.is_call() {
            gap
        } else {
            T::zero()
        });
    }
    let black = |sd: T| {
        if sd.val() <= 0. {
            vanilla_intrinsic(option_type, gap)
        } else {
            ql_vol::black76_with_difference(m1, k_eff, gap, sd, T::one(), option_type.is_call())
        }
    };
    // Repeated deliveries fixed by one shock reduce to a single option.
    // Equal quoted vols may have independent active seeds.
    if n == 1
        || (times.iter().all(|&t| t == times[0])
            && vols
                .iter()
                .all(|v| v.val() == vols[0].val() && !v.has_nonzero_derivative_lanes()))
    {
        let sd = vols[0] * times[0].sqrt();
        return Ok(if matches!(model, EnergyApoModel::Bachelier { .. }) {
            bachelier_undiscounted(
                option_type,
                gap,
                T::zero(),
                sd * weights.iter().sum::<f64>(),
            )
        } else {
            black(sd)
        });
    }
    let (unit, vols) = quoted_vols(vols, times);
    let cov = |i, j| term_covariance(&vols, times, beta, i, j);
    let shares = || {
        fwds.iter()
            .zip(weights)
            .map(|(&f, &w)| f * w / m1)
            .collect::<Vec<_>>()
    };
    match model {
        EnergyApoModel::Bachelier { .. } => {
            let w: Vec<T> = weights.iter().copied().map(T::from_f64).collect();
            let sd = spread_std_dev(weighted_variance(&w, cov))? * unit;
            Ok(bachelier_undiscounted(option_type, gap, T::zero(), sd))
        }
        EnergyApoModel::TurnbullWakeman { .. } => {
            let (sd, _) = match_lognormal(&shares(), unit, cov);
            Ok(black(sd))
        }
        EnergyApoModel::Vorst { .. } => {
            let w_sum: f64 = weights.iter().sum();
            let w: Vec<T> = weights.iter().map(|&w| T::from_f64(w / w_sum)).collect();
            let mut mu = T::zero();
            for i in 0..n {
                mu += (fwds[i].ln() - cov(i, i) * unit * unit * 0.5) * w[i];
            }
            let variance = weighted_variance(&w, cov);
            let sd = spread_std_dev(variance)? * unit;
            let eg = (mu + variance * unit * unit * 0.5).exp() * w_sum;
            // Vorst's mean adjustment preserves the arithmetic exercise gap.
            Ok(if sd.val() == 0. {
                vanilla_intrinsic(option_type, gap)
            } else {
                ql_vol::black76_with_difference(
                    eg,
                    eg - gap,
                    gap,
                    sd,
                    T::one(),
                    option_type.is_call(),
                )
            })
        }
        EnergyApoModel::ExactMomentMatchedShiftedLognormal { .. } => {
            // Central moments in units of E[A] and the common volatility.
            let x = shares();
            let size = n.checked_mul(n).ok_or(EnergyError::InvalidTerms)?;
            let mut d_mat = Vec::new();
            d_mat
                .try_reserve_exact(size)
                .map_err(|_| EnergyError::InvalidTerms)?;
            d_mat.resize(size, T::zero());
            for i in 0..n {
                for j in 0..=i {
                    let d = centered_covariance(cov(i, j), unit, unit);
                    d_mat[i * n + j] = d;
                    d_mat[j * n + i] = d;
                }
            }
            let mut mu2 = T::zero();
            let mut mu3_deg2 = T::zero();
            let mut mu3_deg3 = T::zero();
            for i in 0..n {
                let mut row_i = T::zero();
                for j in 0..n {
                    let xj_dij = x[j] * d_mat[i * n + j];
                    row_i += xj_dij;
                    let x_ij_dij = x[i] * xj_dij;
                    for k in 0..n {
                        mu3_deg3 += x_ij_dij * x[k] * d_mat[i * n + k] * d_mat[j * n + k];
                    }
                }
                mu2 += x[i] * row_i;
                mu3_deg2 += x[i] * row_i * row_i;
            }
            if mu2.val() <= 0. {
                return Ok(vanilla_intrinsic(option_type, gap));
            }
            let raw_mu3 = mu3_deg2 * 3.0 + mu3_deg3 * unit * unit;
            let mu3 = if raw_mu3.val() < 0.0 {
                T::zero()
            } else {
                raw_mu3
            };
            let relative_sd = mu2.sqrt();
            let sd = relative_sd * unit * m1;
            let skew = (mu3 / (mu2 * relative_sd)) * unit;
            // Solve s^3 + 3 s - skew = 0 without subtraction: u^3 = (skew + sqrt(skew^2 + 4)) / 2,
            // s = u - 1/u = skew / (u^2 + 1 + u^-2).
            let u3 = (skew + (skew * skew + 4.0).sqrt()) * 0.5;
            let u = u3.powf(1.0 / 3.0);
            let u2 = u * u;
            let s = skew / (u2 + 1.0 + T::one() / u2);
            if skew.val() <= 1e-4 {
                let base = bachelier_undiscounted(option_type, gap, T::zero(), sd);
                let d = (gap) / sd;
                if d.val().abs() > 38.0 {
                    return Ok(base);
                }
                let d2 = d * d;
                let corr = sd
                    * d.norm_pdf()
                    * (-s * d * 0.5 + s * s * ((d2 * 3.0 - 2.0) * d2 - 7.0) / 24.0);
                return Ok(base + corr);
            }
            let w = s * s;
            let eta = w.ln_1p().max_val(T::zero()).sqrt();
            let mu_y = sd / s;
            let strike_y = mu_y - gap;
            Ok(ql_vol::black76_with_difference(
                mu_y,
                strike_y,
                gap,
                eta,
                T::one(),
                option_type.is_call(),
            ))
        }
    }
}

// ============================================================================
// Dated Calendar / Crack / Spark Spread Strip Options
// ============================================================================

/// Valuation model for [`DatedEnergySpreadStripOption`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergySpreadOptionModel {
    /// Kirk (1995) spread option approximation (`QuantLib::KirkEngine`).
    Kirk,
    /// Bjerksund–Stensland (2011) 3-term closed-form spread option (`QuantLib::BjerksundStenslandSpreadEngine`).
    BjerksundStensland,
    /// Exact Gaussian / Bachelier spread option (supports negative forwards & spreads).
    Bachelier,
}

/// Bjerksund–Stensland spread option with distinct fixing times and signed strikes.
/// Use the QuantLib projection when it beats or ties unconditional exercise.
/// Otherwise take the higher of the always-exercise and never-exercise values.
#[allow(clippy::too_many_arguments)]
pub fn bjerksund_stensland_spread_option<T: Real>(
    f1: T,
    f2: T,
    strike: T,
    vol1: T,
    vol2: T,
    rho: T,
    discount_factor: T,
    t1: f64,
    t2: f64,
    option_type: OptionType,
) -> Result<T, EnergyError> {
    price_two_leg_spread(
        EnergySpreadOptionModel::BjerksundStensland,
        (f1, vol1, t1),
        (f2, vol2, t2),
        (strike, None),
        rho,
        discount_factor,
        option_type,
    )
}

/// Checked standalone Kirk (1995) spread option formula matching `QuantLib::KirkEngine`
/// (`kirkengine.cpp`), generalized to distinct leg fixing times `(t1, t2)` and negative strikes.
#[allow(clippy::too_many_arguments)]
pub fn kirk_spread_option_dated<T: Real>(
    f1: T,
    f2: T,
    strike: T,
    vol1: T,
    vol2: T,
    rho: T,
    discount_factor: T,
    t1: f64,
    t2: f64,
    option_type: OptionType,
) -> Result<T, EnergyError> {
    price_two_leg_spread(
        EnergySpreadOptionModel::Kirk,
        (f1, vol1, t1),
        (f2, vol2, t2),
        (strike, None),
        rho,
        discount_factor,
        option_type,
    )
}

/// Checked standalone Bachelier Gaussian spread option formula for `max(±(F1 - F2 - K), 0)`.
#[allow(clippy::too_many_arguments)]
pub fn bachelier_spread_option<T: Real>(
    f1: T,
    f2: T,
    strike: T,
    normal_vol1: T,
    normal_vol2: T,
    rho: T,
    discount_factor: T,
    t1: f64,
    t2: f64,
    option_type: OptionType,
) -> Result<T, EnergyError> {
    price_two_leg_spread(
        EnergySpreadOptionModel::Bachelier,
        (f1, normal_vol1, t1),
        (f2, normal_vol2, t2),
        (strike, None),
        rho,
        discount_factor,
        option_type,
    )
}

fn price_two_leg_spread<T: Real>(
    model: EnergySpreadOptionModel,
    (f1, vol1, t1): (T, T, f64),
    (f2, vol2, t2): (T, T, f64),
    (strike, strip_gap): (T, Option<T>),
    rho: T,
    df: T,
    opt: OptionType,
) -> Result<T, EnergyError> {
    TapeScope::rollback_on_err(|| {
        let normal = model == EnergySpreadOptionModel::Bachelier;
        if ![f1, f2, strike, vol1, vol2, rho, df]
            .iter()
            .all(|x| x.all_lanes_finite())
            || (!normal && (f1.val() <= 0.0 || f2.val() <= 0.0))
            || vol1.val() < 0.0
            || vol2.val() < 0.0
            || rho.val().abs() > 1.0
            || df.val() <= 0.0
            || !t1.is_finite()
            || !t2.is_finite()
            || t1 < 0.0
            || t2 < 0.0
        {
            return Err(EnergyError::InvalidTerms);
        }
        // A fixing at the origin shifts the strike exactly, as it does for
        // a strip with one live leg. Its quoted volatility is immaterial.
        let ([f1, f2], strike, unit) = if normal {
            ([f1, f2], strike, 1.)
        } else {
            ql_vol::scaled_spread_inputs([f1, f2], strike, false)
        };
        let gap = strip_gap.map_or_else(|| spread_gap(f1, f2, strike), |d| d * unit.recip());
        let value = df
            * if t1 == 0. || t2 == 0. {
                let (f, k, d, sd, direction) = if t1 == 0. {
                    (f2, f1 - strike, -gap, vol2 * t2.sqrt(), flipped(opt))
                } else {
                    (f1, f2 + strike, gap, vol1 * t1.sqrt(), opt)
                };
                if normal {
                    bachelier_undiscounted(direction, d, T::zero(), sd)
                } else {
                    ql_vol::black76_with_difference(f, k, d, sd, T::one(), direction.is_call())
                }
            } else if normal {
                bachelier_undiscounted(
                    opt,
                    gap,
                    T::zero(),
                    two_leg_std_dev(vol1, vol2, t1, t2, rho)?,
                )
            } else {
                lognormal_spread_undiscounted(
                    model,
                    [f1, f2],
                    [vol1, vol2],
                    [t1, t2],
                    rho,
                    (strike, gap),
                    opt,
                )?
            };
        let value = value * unit;
        value
            .all_lanes_finite()
            .then_some(value)
            .ok_or(EnergyError::InvalidValue)
    })
}

fn flipped(opt: OptionType) -> OptionType {
    match opt {
        OptionType::Call => OptionType::Put,
        OptionType::Put => OptionType::Call,
    }
}

fn spread_std_dev<T: Real>(variance: T) -> Result<T, EnergyError> {
    if !variance.all_lanes_finite() {
        return Err(EnergyError::InvalidValue);
    }
    // A perfect hedge has zero variance. Avoid the singular AD derivative of sqrt(0).
    Ok(if variance.val() <= 0.0 {
        T::zero()
    } else {
        variance.sqrt()
    })
}

fn two_leg_std_dev<T: Real>(v1: T, v2: T, t1: f64, t2: f64, rho: T) -> Result<T, EnergyError> {
    if t1 == t2 {
        let sd = ql_math::correlated_difference_std_dev(v1, v2, rho) * t1.sqrt();
        return if sd.all_lanes_finite() {
            Ok(sd)
        } else {
            Err(EnergyError::InvalidValue)
        };
    }
    let common = t1.min(t2);
    let unit = vol_unit([v1, v2]);
    let (v1, v2) = (in_units(v1, unit), in_units(v2, unit));
    let gap = v1 - v2;
    // On the shared fixing interval, square the difference before adding decorrelation risk.
    Ok(unit
        * spread_std_dev(
            (gap * gap + (T::one() - rho) * v1 * v2 * 2.0) * common
                + v1 * v1 * (t1 - common)
                + v2 * v2 * (t2 - common),
        )?)
}

fn lognormal_spread_undiscounted<T: Real>(
    model: EnergySpreadOptionModel,
    forwards: [T; 2],
    vols: [T; 2],
    times: [f64; 2],
    rho: T,
    (strike, gap): (T, T),
    opt: OptionType,
) -> Result<T, EnergyError> {
    // Swapping the legs for negative strikes keeps b in (0, 1].
    let (i, j, k, gap, opt) = if strike.val() < 0.0 {
        (1, 0, -strike, -gap, flipped(opt))
    } else {
        (0, 1, strike, gap, opt)
    };
    let (f1, f2) = (forwards[i], forwards[j]);
    let (v1, v2) = (vols[i], vols[j]);
    let (t1, t2) = (times[i], times[j]);
    // On identical shocks the stochastic legs cancel, even if adding K
    // to either forward rounds back to the original quote.
    if model == EnergySpreadOptionModel::BjerksundStensland
        && rho.val() == 1.
        && t1 == t2
        && v1.val() == v2.val()
        && f1.val() == f2.val()
        && gap.val() == -k.val()
    {
        return Ok(vanilla_intrinsic(opt, gap));
    }
    let a = f2 + k;
    let b = f2 / a;
    let sd = if t1 == t2 {
        kirk_deviation(f2, k, v1, v2, rho) * t1.sqrt()
    } else {
        two_leg_std_dev(v1, b * v2, t1, t2, rho)?
    };
    if sd.val() <= 0. {
        return Ok(vanilla_intrinsic(opt, gap));
    }
    let kirk = |side: OptionType| {
        ql_vol::black76_with_difference(f1, a, gap, sd, T::one(), side.is_call())
    };
    if model == EnergySpreadOptionModel::Kirk
        || (k.val() == 0.0 && !k.has_nonzero_derivative_lanes())
        || (v2.val() == 0. && !v2.has_nonzero_derivative_lanes())
    {
        return Ok(kirk(opt));
    }
    let log_m = if gap.val().abs() < a.val() * 1e-6 {
        (gap / a).ln_1p()
    } else {
        (f1 / a).ln()
    };
    let numerator = if t1 == t2 && rho.val() == 1. && k.val() < f2.val() {
        (kirk_residual(f2, k, v1, v2) + (rho - 1.) * v1) * t1
    } else {
        rho * v1 * t1.min(t2) - b * v2 * t2
    };
    let shift = if sd.val() < 1e-80 {
        ql_math::scaled_math::mul_ratio(v2, numerator, sd)
    } else {
        numerator * v2 / sd
    };
    let d1 = log_m / sd + sd * 0.5;
    let d0 = d1 - sd;

    // Use one projection for both sides, then add intrinsic by parity.
    let side = if gap.val() > 0. {
        OptionType::Put
    } else {
        OptionType::Call
    };
    // Relative to Kirk the two shifted probabilities have cancelling
    // linear terms. Expand the small remainder, including its curvature.
    let projected = if shift.val().abs() < 1e-3 {
        if d0.val().abs() > 39. {
            return Ok(kirk(opt));
        }
        let (u, v) = ((k / a) * shift, -b * shift);
        let d = d0;
        let d2 = d * d;
        let rem = |h: T| {
            h * h
                * (-d * 0.5
                    + h * ((d2 - 1.) / 6.
                        + h * (d * (-d2 + 3.) / 24. + h * ((d2 - 6.) * d2 + 3.) / 120.)))
        };
        kirk(side) - d.norm_pdf() * (f2 * rem(u) + k * rem(v))
    } else {
        let cp = if side.is_call() { 1.0 } else { -1.0 };
        let inc = |h: T| ql_math::normal_cdf_increment(d1 * cp, (h - sd) * cp);
        (gap * (d1 * cp).norm_cdf() - f2 * inc((k / a) * shift) - k * inc(-b * shift)) * cp
    };
    if !projected.all_lanes_finite() {
        return Err(EnergyError::InvalidValue);
    }
    // Both unconditional rules are feasible and preserve call–put parity.
    let time_value = projected.max_val(T::zero());
    Ok(if opt == side {
        time_value
    } else {
        time_value + if opt.is_call() { gap } else { -gap }
    })
}

/// Definition of one commodity leg in a [`DatedEnergySpreadStripOption`].
///
/// Each leg resolves its index at its period `fixing_date`, applies `physical_bridge` + FX into
/// `payment_currency` per period `quantity_unit`, adds optional fixed `basis`, and multiplies by
/// `signed_weight` (e.g. `+1.0` Power and `-1.0` Heat-rate-bridged Gas for a spark spread;
/// `+2/3` RBOB, `+1/3` ULSD, `-1.0` WTI for a 3:2:1 crack spread; `+1.0` Prompt, `-1.0` Deferred
/// on the same index for a calendar spread).
#[derive(Clone, Debug)]
pub struct DatedSpreadLegSpec<T: Real = f64> {
    pub index: EnergyIndex,
    pub signed_weight: f64,
    pub basis: Option<CommodityMoneyQuote<T>>,
    pub physical_bridge: CommodityPhysicalBridge,
    pub price_fx: EnergyFxTiming,
}

/// One settlement period of a [`DatedEnergySpreadStripOption`] (supporting 2-leg or 3-leg spreads).
#[derive(Clone, Debug)]
pub struct DatedSpreadStripPeriod<T: Real = f64> {
    pub delivery_date: Date,
    /// Per-leg fixing dates (must match `legs.len()`; distinct dates define a calendar spread!).
    pub leg_fixing_dates: Vec<Date>,
    pub payment_date: Date,
    pub quantity: f64,
    pub quantity_unit: StandardCommodityUnit,
    pub strike: CommodityMoneyQuote<T>,
    pub option_type: OptionType,
}

/// Per-period valuation breakdown of [`DatedEnergySpreadStripOption`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedSpreadStripPeriodValue<T: Real = f64> {
    pub period: usize,
    pub payment_date: Date,
    /// Resolved converted leg prices `(signed_weight * converted_price)` in `payment_currency / quantity_unit`.
    pub weighted_leg_forwards: Vec<T>,
    pub expected_spread: T,
    pub converted_strike: T,
    pub live_legs: usize,
    pub local_pv: T,
    pub reporting_pv: T,
}

/// Aggregate result of [`DatedEnergySpreadStripOption::price`].
#[derive(Clone, Debug, PartialEq)]
pub struct DatedEnergySpreadStripValue<T: Real = f64> {
    pub npv: T,
    pub periods: Vec<DatedSpreadStripPeriodValue<T>>,
}

/// Dated Calendar, Spark, and Crack (2-leg or 3-leg basket) Spread Option Strip over
/// `EnergyIndexMarket`, `DatedCommodityPrices`, and [`StandardCommodityUnit`].
#[derive(Clone, Debug)]
pub struct DatedEnergySpreadStripOption<T: Real = f64> {
    pub legs: Vec<DatedSpreadLegSpec<T>>,
    pub payment_currency: String,
    pub strike_bridge: CommodityPhysicalBridge,
    pub strike_fx: EnergyFxTiming,
    periods: Vec<DatedSpreadStripPeriod<T>>,
}

impl<T: Real> DatedEnergySpreadStripOption<T> {
    pub fn new(
        legs: Vec<DatedSpreadLegSpec<T>>,
        payment_currency: impl Into<String>,
        strike_bridge: CommodityPhysicalBridge,
        strike_fx: EnergyFxTiming,
        periods: Vec<DatedSpreadStripPeriod<T>>,
    ) -> Result<Self, EnergyError> {
        let payment_currency = payment_currency.into();
        if !label(&payment_currency) || !(2..=3).contains(&legs.len()) || periods.is_empty() {
            return Err(EnergyError::InvalidTerms);
        }
        strike_bridge.validate()?;
        Self::validate_legs(&legs)?;
        for p in &periods {
            if p.leg_fixing_dates.len() != legs.len()
                || p.leg_fixing_dates.iter().any(|&fd| fd > p.payment_date)
                || !p.quantity.is_finite()
                || p.quantity <= 0.0
                || !label(&p.strike.currency)
                || !p.strike.amount.all_lanes_finite()
            {
                return Err(EnergyError::InvalidTerms);
            }
            strike_bridge.price_factor_in(p.strike.unit, p.quantity_unit)?;
            for l in &legs {
                l.physical_bridge
                    .price_factor_in(l.index.unit().into(), p.quantity_unit)?;
                if let Some(b) = &l.basis {
                    l.physical_bridge.price_factor_in(b.unit, p.quantity_unit)?;
                }
            }
        }
        Ok(Self {
            legs,
            payment_currency,
            strike_bridge,
            strike_fx,
            periods,
        })
    }

    fn validate_legs(legs: &[DatedSpreadLegSpec<T>]) -> Result<(), EnergyError> {
        for leg in legs {
            if !leg.signed_weight.is_finite() || leg.signed_weight == 0.0 {
                return Err(EnergyError::InvalidTerms);
            }
            leg.physical_bridge.validate()?;
            if let Some(b) = &leg.basis
                && (!label(&b.currency) || !b.amount.all_lanes_finite())
            {
                return Err(EnergyError::InvalidTerms);
            }
        }
        Ok(())
    }

    pub fn periods(&self) -> &[DatedSpreadStripPeriod<T>] {
        &self.periods
    }

    /// Price all entitled spread-option strip periods into `report_currency` at `dates.npv_date`.
    ///
    /// - `leg_markets` provides one [` super::EnergyIndexMarket `] slice corresponding to `self.legs`.
    /// - `volatility(leg_idx, fixing_date, t_fix, converted_leg_price)` returns annualized Black
    ///   (or normal, for `Bachelier` — per unit of converted leg price before `signed_weight`) volatility.
    /// - `correlation(leg_i, leg_j, fix_i, fix_j)` returns pairwise correlation $\rho_{ij} \in [-1, 1]$.
    ///   For two opposite lognormal legs, a zero volatility with active sensitivities
    ///   still needs its correlation with a live leg. It does not increase `live_legs`.
    #[allow(clippy::too_many_arguments)]
    pub fn price(
        &self,
        as_of: Date,
        report_currency: &str,
        leg_markets: &[super::EnergyIndexMarket<'_, T>],
        discount_currency: &str,
        discount: &dyn ql_curves::YieldTermStructure<T>,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        vol_reference: Date,
        vol_clock: &DayCounter,
        model: EnergySpreadOptionModel,
        mut volatility: impl FnMut(usize, Date, f64, T) -> Result<T, EnergyError>,
        mut correlation: impl FnMut(usize, usize, Date, Date) -> Result<T, EnergyError>,
        mut fx: impl FnMut(EnergyFxQuery<'_>) -> Result<T, EnergyError>,
    ) -> Result<DatedEnergySpreadStripValue<T>, EnergyError> {
        TapeScope::rollback_on_err(|| {
            if dates.settlement < as_of
                || !label(report_currency)
                || leg_markets.len() != self.legs.len()
                || self
                    .periods
                    .iter()
                    .any(|p| p.leg_fixing_dates.len() != self.legs.len())
                || self.payment_currency != discount_currency
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(EnergyError::InvalidTerms);
            }
            Self::validate_legs(&self.legs)?;
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let is_normal = model == EnergySpreadOptionModel::Bachelier;
            let mut rate = |from: &str, to: &str, d: Date, purpose: EnergyFxUse| {
                exchange_rate(&mut fx, from, to, d, purpose)
            };

            let mut total_npv = T::zero();
            let mut period_vals = Vec::new();
            let n_legs = self.legs.len();

            for (p_idx, p) in self.periods.iter().enumerate() {
                if !dates.entitled(p.payment_date) {
                    continue;
                }
                let df = disc.at(p.payment_date)?;

                let strike_factor = self
                    .strike_bridge
                    .price_factor_in(p.strike.unit, p.quantity_unit)?;
                let (sk_date, sk_use) =
                    self.strike_fx
                        .resolve(as_of, p.delivery_date, p.payment_date);
                let sk_fx = rate(&p.strike.currency, &self.payment_currency, sk_date, sk_use)?;
                let k_conv = convert_price(p.strike.amount, sk_fx, strike_factor);

                #[derive(Clone, Copy)]
                struct LiveLeg<U: Real> {
                    leg_idx: usize,
                    fix_date: Date,
                    signed_val: U, // signed_weight * conv_price
                    vol: U,
                    t_fix: f64,
                }

                let mut weighted_forwards = Vec::with_capacity(n_legs);
                let mut realized_sum = ql_math::sample_moments::OrderedSum::default();
                let mut total = ql_math::sample_moments::OrderedSum::default();
                let mut live: Vec<LiveLeg<T>> = Vec::with_capacity(n_legs);
                let mut active_zero = None;

                for l_idx in 0..n_legs {
                    let leg = &self.legs[l_idx];
                    let fix_d = p.leg_fixing_dates[l_idx];
                    let (fx_d, fx_u) = leg.price_fx.resolve(as_of, fix_d, p.payment_date);
                    let u_fac = leg
                        .physical_bridge
                        .price_factor_in(leg.index.unit().into(), p.quantity_unit)?;
                    let (raw, src) = leg_markets[l_idx].price(&leg.index, fix_d, as_of)?;
                    let ex = rate(leg.index.currency(), &self.payment_currency, fx_d, fx_u)?;
                    let mut conv = convert_price(raw, ex, u_fac);
                    if let Some(b) = &leg.basis {
                        let bf = leg
                            .physical_bridge
                            .price_factor_in(b.unit, p.quantity_unit)?;
                        let bex = rate(&b.currency, &self.payment_currency, fx_d, fx_u)?;
                        conv += convert_price(b.amount, bex, bf);
                    }
                    let w_val = conv * leg.signed_weight;
                    if !w_val.all_lanes_finite() {
                        return Err(EnergyError::InvalidValue);
                    }
                    weighted_forwards.push(w_val);
                    total.add(w_val);

                    match src {
                        EnergyPriceSource::Known | EnergyPriceSource::Fixed => {
                            realized_sum.add(w_val);
                        }
                        EnergyPriceSource::Forecast => {
                            let t_fix = fixing_time(vol_clock, vol_reference, fix_d)?;
                            if t_fix == 0. {
                                realized_sum.add(w_val);
                                continue;
                            }
                            if !is_normal && conv.val() <= 0.0 {
                                return Err(EnergyError::InvalidPrice);
                            }
                            let vol = volatility(l_idx, fix_d, t_fix, conv)?;
                            if !vol.all_lanes_finite() || vol.val() < 0.0 {
                                return Err(EnergyError::InvalidTerms);
                            }
                            if vol.val() == 0.0
                                && (!is_normal || !vol.has_nonzero_derivative_lanes())
                            {
                                if n_legs == 2 && vol.has_nonzero_derivative_lanes() {
                                    active_zero = Some((vol, t_fix));
                                }
                                realized_sum.add(w_val);
                            } else {
                                live.push(LiveLeg {
                                    leg_idx: l_idx,
                                    fix_date: fix_d,
                                    signed_val: w_val,
                                    vol,
                                    t_fix,
                                });
                            }
                        }
                    }
                }

                let expected_spread = total.value();
                total.add(-k_conv);
                let gap = total.value();
                realized_sum.add(-k_conv);
                let k_rem = -realized_sum.value();
                let live_legs = live.len();

                let unit_pv = match live_legs {
                    0 => df * vanilla_intrinsic(p.option_type, gap),
                    1 => {
                        let l0 = live[0];
                        let w_abs = self.legs[l0.leg_idx].signed_weight.abs();
                        if is_normal {
                            let sd = l0.vol * (w_abs * l0.t_fix.sqrt());
                            df * bachelier_undiscounted(p.option_type, gap, T::zero(), sd)
                        } else {
                            let negative = l0.signed_val.val() < 0.;
                            let sign = if negative { -1. } else { 1. };
                            let f = l0.signed_val * sign;
                            let sd = l0.vol * l0.t_fix.sqrt();
                            let is_call = p.option_type.is_call() != negative;
                            let price = ql_vol::black76_price_with_difference(
                                f,
                                k_rem * sign,
                                gap * sign,
                                sd,
                                T::one(),
                                df,
                                is_call,
                            );
                            // Keep the exact one-asset primal and the joint
                            // covariance limit of a quoted zero volatility.
                            if let Some((vol, t)) = active_zero
                                && weighted_forwards[1 - l0.leg_idx].val() * sign < 0.
                            {
                                let dates = &p.leg_fixing_dates;
                                let rho = correlation(0, 1, dates[0], dates[1])?;
                                if !rho.all_lanes_finite() || rho.val().abs() > 1. {
                                    return Err(EnergyError::InvalidTerms);
                                }
                                let joint = ql_vol::lognormal_spread_price(
                                    [f, -weighted_forwards[1 - l0.leg_idx] * sign],
                                    [sd, vol * t.sqrt()],
                                    rho * (t.min(l0.t_fix) / t.max(l0.t_fix)).sqrt(),
                                    k_conv * sign,
                                    is_call,
                                )
                                .map_err(|_| EnergyError::InvalidValue)?
                                    * df;
                                T::from_f64(price.val()) + (joint - joint.val())
                            } else {
                                price
                            }
                        }
                    }
                    2 => {
                        let (l0, l1) = (live[0], live[1]);
                        let rho = correlation(l0.leg_idx, l1.leg_idx, l0.fix_date, l1.fix_date)?;
                        if !rho.all_lanes_finite() || rho.val().abs() > 1.0 {
                            return Err(EnergyError::InvalidTerms);
                        }
                        if is_normal {
                            let w0 = self.legs[l0.leg_idx].signed_weight;
                            let w1 = self.legs[l1.leg_idx].signed_weight;
                            let nv0 = l0.vol * w0.abs();
                            let nv1 = l1.vol * w1.abs();
                            let sgn = if (w0 > 0.0) == (w1 > 0.0) { -1.0 } else { 1.0 };
                            price_two_leg_spread(
                                model,
                                (l0.signed_val, nv0, l0.t_fix),
                                (-l1.signed_val, nv1, l1.t_fix),
                                (k_rem, Some(gap)),
                                rho * sgn,
                                df,
                                p.option_type,
                            )?
                        } else if (l0.signed_val.val() > 0.0) != (l1.signed_val.val() > 0.0) {
                            let (pos, neg) = if l0.signed_val.val() > 0.0 {
                                (l0, l1)
                            } else {
                                (l1, l0)
                            };
                            price_two_leg_spread(
                                model,
                                (pos.signed_val, pos.vol, pos.t_fix),
                                (-neg.signed_val, neg.vol, neg.t_fix),
                                (k_rem, Some(gap)),
                                rho,
                                df,
                                p.option_type,
                            )?
                        } else {
                            df * lognormal_basket_undiscounted(
                                model,
                                [l0.signed_val, l1.signed_val],
                                [l0.vol, l1.vol],
                                [l0.t_fix, l1.t_fix],
                                [[T::one(), rho], [rho, T::one()]],
                                (k_rem, gap),
                                p.option_type,
                            )?
                        }
                    }
                    3 => {
                        let [l0, l1, l2] = [live[0], live[1], live[2]];
                        let r01 = correlation(l0.leg_idx, l1.leg_idx, l0.fix_date, l1.fix_date)?;
                        let r02 = correlation(l0.leg_idx, l2.leg_idx, l0.fix_date, l2.fix_date)?;
                        let r12 = correlation(l1.leg_idx, l2.leg_idx, l1.fix_date, l2.fix_date)?;
                        if ![r01, r02, r12]
                            .iter()
                            .all(|r| r.all_lanes_finite() && r.val().abs() <= 1.0)
                            || !ql_math::is_psd_correlation3(r01.val(), r02.val(), r12.val())
                        {
                            return Err(EnergyError::InvalidTerms);
                        }
                        let rmat = [
                            [T::one(), r01, r02],
                            [r01, T::one(), r12],
                            [r02, r12, T::one()],
                        ];
                        if is_normal {
                            let ls = [l0, l1, l2];
                            // Form each covariance row's net exposure before the quadratic form.
                            let loads = ls.map(|l| l.vol * self.legs[l.leg_idx].signed_weight);
                            let unit = vol_unit(loads.map(Real::abs));
                            let loads = loads.map(|v| in_units(v, unit));
                            let mut var = T::zero();
                            for i in 0..3 {
                                let mut row = T::zero();
                                for j in 0..3 {
                                    row += rmat[i][j] * loads[j] * ls[i].t_fix.min(ls[j].t_fix);
                                }
                                var += loads[i] * row;
                            }
                            df * bachelier_undiscounted(
                                p.option_type,
                                gap,
                                T::zero(),
                                spread_std_dev(var)? * unit,
                            )
                        } else {
                            df * lognormal_basket_undiscounted(
                                model,
                                [l0.signed_val, l1.signed_val, l2.signed_val],
                                [l0.vol, l1.vol, l2.vol],
                                [l0.t_fix, l1.t_fix, l2.t_fix],
                                rmat,
                                (k_rem, gap),
                                p.option_type,
                            )?
                        }
                    }
                    _ => return Err(EnergyError::InvalidTerms),
                };

                let local_pv = unit_pv * p.quantity;
                let rep_fx = rate(
                    &self.payment_currency,
                    report_currency,
                    dates.npv_date,
                    EnergyFxUse::Reporting,
                )?;
                let reporting_pv = local_pv * rep_fx;
                if ![expected_spread, k_conv, local_pv, reporting_pv]
                    .iter()
                    .all(|v| v.all_lanes_finite())
                {
                    return Err(EnergyError::InvalidValue);
                }
                total_npv += reporting_pv;
                period_vals.push(DatedSpreadStripPeriodValue {
                    period: p_idx,
                    payment_date: p.payment_date,
                    weighted_leg_forwards: weighted_forwards,
                    expected_spread,
                    converted_strike: k_conv,
                    live_legs,
                    local_pv,
                    reporting_pv,
                });
            }

            if !total_npv.all_lanes_finite() {
                return Err(EnergyError::InvalidValue);
            }
            Ok(DatedEnergySpreadStripValue {
                npv: total_npv,
                periods: period_vals,
            })
        })
    }
}

// Moment-match the positive and negative sub-baskets, preserving exact hedges.
fn lognormal_basket_undiscounted<T: Real, const N: usize>(
    model: EnergySpreadOptionModel,
    signed_vals: [T; N],
    vols: [T; N],
    times: [f64; N],
    rhos: [[T; N]; N],
    (k, gap): (T, T),
    opt: OptionType,
) -> Result<T, EnergyError> {
    let side = signed_vals.map(|v| usize::from(v.val() < 0.0));
    let mut means = [T::zero(); 2];
    for i in 0..N {
        means[side[i]] += signed_vals[i].abs();
    }
    let weights: [T; N] = std::array::from_fn(|i| signed_vals[i].abs() / means[side[i]]);
    let units = [0, 1].map(|p| vol_unit((0..N).filter(|&i| side[i] == p).map(|i| vols[i])));
    let vols: [T; N] = std::array::from_fn(|i| in_units(vols[i], units[side[i]]));
    let log_cov = |p: usize, q: usize| {
        if means[p].val() == 0.0 || means[q].val() == 0.0 {
            return T::zero();
        }
        let pairs = (0..N)
            .filter(|&i| side[i] == p)
            .flat_map(|i| (0..N).filter(|&j| side[j] == q).map(move |j| (i, j)));
        if units[p].val() != 1. || units[q].val() != 1. {
            let sum = pairs.fold(T::zero(), |sum, (i, j)| {
                let c = rhos[i][j] * vols[i] * vols[j] * times[i].min(times[j]);
                sum + weights[i] * weights[j] * centered_covariance(c, units[p], units[q])
            });
            return log_covariance(sum, units[p], units[q]);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut shift = f64::NEG_INFINITY;
        for (i, j) in pairs.clone() {
            let c = rhos[i][j].val() * vols[i].val() * vols[j].val() * times[i].min(times[j]);
            lo = lo.min(c);
            hi = hi.max(c);
            shift = shift.max(c + weights[i].val().ln() + weights[j].val().ln());
        }
        // Keep small covariance differences with expm1. For a wide range use log-sum-exp
        // including both weights, since even a tiny leg can dominate the second moment.
        let wide = hi - lo > 1.0;
        let mut sum = T::zero();
        for (i, j) in pairs {
            let c = rhos[i][j] * vols[i] * vols[j] * times[i].min(times[j]);
            sum += if wide {
                (c + weights[i].ln() + weights[j].ln() - shift).exp()
            } else {
                weights[i] * weights[j] * (c - lo).exp_m1()
            };
        }
        if wide {
            sum.ln() + shift
        } else {
            sum.ln_1p() + lo
        }
    };

    let (sp, sn) = (
        spread_std_dev(log_cov(0, 0))?,
        spread_std_dev(log_cov(1, 1))?,
    );
    if means[1].val() == 0.0 {
        return Ok(black_std(opt, means[0], k, gap, sp * units[0]));
    }
    if means[0].val() == 0.0 {
        return Ok(black_std(flipped(opt), means[1], -k, -gap, sn * units[1]));
    }

    let cov = log_cov(0, 1);
    let limit = sp * sn;
    let rho = if limit.val() == 0.0 {
        T::zero()
    } else if cov.val().abs() > limit.val() {
        T::from_f64(cov.val().signum())
    } else {
        cov / limit
    };
    price_two_leg_spread(
        model,
        (means[0], sp * units[0], 1.),
        (means[1], sn * units[1], 1.),
        (k, Some(gap)),
        rho,
        T::one(),
        opt,
    )
}
