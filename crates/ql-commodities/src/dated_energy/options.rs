//! Dated commodity Average Price Options (`DatedEnergyAveragePriceOption`) and
//! Calendar / Crack / Spark Spread Strip Options (`DatedEnergySpreadStripOption`) over
//! [`EnergyMarket`], [`DatedCommodityPrices`], and [`StandardCommodityUnit`].

use super::{
    EnergyError, EnergyFxQuery, EnergyFxTiming, EnergyFxUse, EnergyIndex, EnergyLegMarket,
    EnergyObservation, EnergyPriceSource, StandardCommodityUnit, convert_price, exchange_rate,
    market::label, normalize_observations,
};
use ql_ad::{Real, TapeScope};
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
            let idx_mkt = leg_market
                .index
                .as_ref()
                .ok_or(EnergyError::MissingMarket)?;

            let mut rate = |from: &str, to: &str, d: Date, purpose: EnergyFxUse| {
                exchange_rate(&mut fx, from, to, d, purpose)
            };

            let mut total_npv = T::zero();
            let mut period_vals = Vec::new();

            for (p_idx, p) in self.periods.iter().enumerate() {
                if !dates.entitled(p.payment_date) {
                    continue;
                }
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
                let mut future_fwds: Vec<T> = Vec::new();
                let mut future_weights: Vec<f64> = Vec::new();
                let mut future_times: Vec<f64> = Vec::new();
                let mut future_vols: Vec<T> = Vec::new();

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
                    let mut conv_px = convert_price(raw_px, ex, idx_unit_factor);
                    if let Some(b) = &self.basis {
                        let bf = self
                            .physical_bridge
                            .price_factor_in(b.unit, p.quantity_unit)?;
                        let bex = rate(&b.currency, &self.payment_currency, fx_date, fx_use)?;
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
                            if !is_normal && conv_px.val() <= 0.0 {
                                return Err(EnergyError::InvalidPrice);
                            }
                            if o.fixing_date < vol_reference {
                                return Err(EnergyError::InvalidTerms);
                            }
                            let t_fix = if o.fixing_date == vol_reference {
                                0.0
                            } else {
                                vol_clock.year_fraction(vol_reference, o.fixing_date, None, None)
                            };
                            if !t_fix.is_finite() || t_fix < 0.0 {
                                return Err(EnergyError::InvalidTerms);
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

                let future_count = future_fwds.len();
                let m1: T = future_fwds
                    .iter()
                    .zip(future_weights.iter())
                    .fold(T::zero(), |acc, (&f, &w)| acc + f * w);
                let k_eff = k_conv - realized_avg;

                let unit_option_undisc = if future_count == 0 {
                    vanilla_intrinsic(p.option_type, realized_avg - k_conv)
                } else {
                    price_apo_future_slice(
                        p.option_type,
                        k_eff,
                        m1,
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
                if ![realized_avg, m1, k_conv, k_eff, local_pv, reporting_pv]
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
                    future_expected_average: m1,
                    total_expected_average: realized_avg + m1,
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
fn black_undiscounted<T: Real>(option_type: OptionType, forward: T, strike: T, std_dev: T) -> T {
    if strike.val() <= 0.0 {
        return match option_type {
            OptionType::Call => forward - strike,
            OptionType::Put => T::zero(),
        };
    }
    if std_dev.val() <= 1e-15 {
        return vanilla_intrinsic(option_type, forward - strike);
    }
    ql_vol::black76_undiscounted(forward, strike, std_dev, T::one(), option_type.is_call())
}

#[inline]
fn bachelier_undiscounted<T: Real>(
    option_type: OptionType,
    forward: T,
    strike: T,
    std_dev: T,
) -> T {
    if std_dev.val() <= 1e-15 {
        return vanilla_intrinsic(option_type, forward - strike);
    }
    let diff = forward - strike;
    let d = diff / std_dev;
    match option_type {
        OptionType::Call => diff * d.norm_cdf() + std_dev * d.norm_pdf(),
        OptionType::Put => (-diff) * (-d).norm_cdf() + std_dev * d.norm_pdf(),
    }
}

#[allow(clippy::too_many_arguments)]
fn price_apo_future_slice<T: Real>(
    option_type: OptionType,
    k_eff: T,
    m1: T,
    fwds: &[T],
    weights: &[f64],
    times: &[f64],
    vols: &[T],
    beta: T,
    model: EnergyApoModel<T>,
) -> Result<T, EnergyError> {
    let n = fwds.len();
    match model {
        EnergyApoModel::Bachelier { .. } => {
            let mut var_n = T::zero();
            for i in 0..n {
                var_n += vols[i] * vols[i] * (weights[i] * weights[i] * times[i]);
                for j in 0..i {
                    let dt = (times[i] - times[j]).abs();
                    let t_min = times[i].min(times[j]);
                    let rho = (-beta * dt).exp();
                    var_n += rho * vols[i] * vols[j] * (2.0 * weights[i] * weights[j] * t_min);
                }
            }
            let sd = var_n.max_val(T::zero()).sqrt();
            Ok(bachelier_undiscounted(option_type, m1, k_eff, sd))
        }
        EnergyApoModel::TurnbullWakeman { .. } => {
            // Guaranteed exercise / OTM when k_eff <= 0 (`turnbullwakemanasianengine.cpp:63-80`).
            if k_eff.val() <= 0.0 {
                return Ok(match option_type {
                    OptionType::Call => m1 - k_eff,
                    OptionType::Put => T::zero(),
                });
            }
            let mut mu2 = T::zero();
            for i in 0..n {
                let xi = fwds[i] * weights[i];
                let d_ii = (vols[i] * vols[i] * times[i]).exp_m1();
                mu2 += xi * xi * d_ii;
                for j in 0..i {
                    let xj = fwds[j] * weights[j];
                    let dt = (times[i] - times[j]).abs();
                    let t_min = times[i].min(times[j]);
                    let rho = (-beta * dt).exp();
                    let d_ij = (rho * vols[i] * vols[j] * t_min).exp_m1();
                    mu2 += xi * xj * d_ij * 2.0;
                }
            }
            let rel_var = (mu2 / (m1 * m1)).max_val(T::zero());
            let std_dev = rel_var.ln_1p().max_val(T::zero()).sqrt();
            Ok(black_undiscounted(option_type, m1, k_eff, std_dev))
        }
        EnergyApoModel::Vorst { .. } => {
            if k_eff.val() <= 0.0 {
                return Ok(match option_type {
                    OptionType::Call => m1 - k_eff,
                    OptionType::Put => T::zero(),
                });
            }
            let w_sum: f64 = weights.iter().sum();
            let w_tilde: Vec<f64> = weights.iter().map(|&w| w / w_sum).collect();
            let mut mu_g = T::zero();
            let mut v_g = T::zero();
            for i in 0..n {
                let c_ii = vols[i] * vols[i] * times[i];
                mu_g += (fwds[i].ln() - c_ii * 0.5) * w_tilde[i];
                v_g += c_ii * (w_tilde[i] * w_tilde[i]);
                for j in 0..i {
                    let dt = (times[i] - times[j]).abs();
                    let t_min = times[i].min(times[j]);
                    let rho = (-beta * dt).exp();
                    let c_ij = rho * vols[i] * vols[j] * t_min;
                    v_g += c_ij * (2.0 * w_tilde[i] * w_tilde[j]);
                }
            }
            let eg_unit = (mu_g + v_g * 0.5).exp();
            let eg_scaled = eg_unit * w_sum;
            // Vorst (1992) strike adjustment: K_vorst = K_eff - (E[A] - E[G]).
            let k_vorst = k_eff - (m1 - eg_scaled);
            let sd_g = v_g.max_val(T::zero()).sqrt();
            Ok(black_undiscounted(option_type, eg_scaled, k_vorst, sd_g))
        }
        EnergyApoModel::ExactMomentMatchedShiftedLognormal { .. } => {
            if k_eff.val() <= 0.0 {
                return Ok(match option_type {
                    OptionType::Call => m1 - k_eff,
                    OptionType::Put => T::zero(),
                });
            }
            // Tabulate d_ij = expm1(C_ij) to evaluate central moments (mu2, mu3) without cancellation.
            let x: Vec<T> = fwds
                .iter()
                .zip(weights.iter())
                .map(|(&f, &w)| f * w)
                .collect();
            let mut d_mat = vec![T::zero(); n * n];
            for i in 0..n {
                d_mat[i * n + i] = (vols[i] * vols[i] * times[i]).exp_m1();
                for j in 0..i {
                    let dt = (times[i] - times[j]).abs();
                    let t_min = times[i].min(times[j]);
                    let rho = (-beta * dt).exp();
                    let d = (rho * vols[i] * vols[j] * t_min).exp_m1();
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
            if mu2.val() <= 1e-24 * (m1.val() * m1.val()).max(1.0) {
                return Ok(vanilla_intrinsic(option_type, m1 - k_eff));
            }
            let raw_mu3 = mu3_deg2 * 3.0 + mu3_deg3;
            let mu3 = if raw_mu3.val() < 0.0 {
                T::zero()
            } else {
                raw_mu3
            };
            let sd = mu2.sqrt();
            let skew = mu3 / (mu2 * sd);
            // Solve s^3 + 3 s - skew = 0 without subtraction: u^3 = (skew + sqrt(skew^2 + 4)) / 2,
            // s = u - 1/u = skew / (u^2 + 1 + u^-2).
            let u3 = (skew + (skew * skew + 4.0).sqrt()) * 0.5;
            let u = u3.powf(1.0 / 3.0);
            let u2 = u * u;
            let s = skew / (u2 + 1.0 + T::one() / u2);
            if skew.val() <= 1e-4 {
                let base = bachelier_undiscounted(option_type, m1, k_eff, sd);
                let d = (m1 - k_eff) / sd;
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
            let strike_y = mu_y + (k_eff - m1);
            Ok(black_undiscounted(option_type, mu_y, strike_y, eta))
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

/// Checked standalone Bjerksund–Stensland (2011) spread option formula matching
/// `QuantLib::BjerksundStenslandSpreadEngine` (`bjerksundstenslandspreadengine.cpp` at `156c70ecb`),
/// generalized to distinct leg fixing times `(t1, t2)` for calendar spreads and exact negative-strike symmetry.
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
        strike,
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
        strike,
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
        strike,
        rho,
        discount_factor,
        option_type,
    )
}

fn price_two_leg_spread<T: Real>(
    model: EnergySpreadOptionModel,
    (f1, vol1, t1): (T, T, f64),
    (f2, vol2, t2): (T, T, f64),
    strike: T,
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
        let value = df
            * if normal {
                bachelier_undiscounted(
                    opt,
                    f1 - f2,
                    strike,
                    two_leg_std_dev(vol1, vol2, t1, t2, rho)?,
                )
            } else {
                lognormal_spread_undiscounted(
                    model,
                    [f1, f2],
                    [vol1, vol2],
                    [t1, t2],
                    rho,
                    strike,
                    opt,
                )?
            };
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
    let common = t1.min(t2);
    let gap = v1 - v2;
    if t1 == t2 && rho.val() == 1.0 && !rho.has_nonzero_derivative_lanes() {
        return Ok(if gap.val() == 0.0 {
            T::zero()
        } else {
            gap.abs() * common.sqrt()
        });
    }
    // On the shared fixing interval, square the difference before adding decorrelation risk.
    spread_std_dev(
        (gap * gap + (T::one() - rho) * v1 * v2 * 2.0) * common
            + v1 * v1 * (t1 - common)
            + v2 * v2 * (t2 - common),
    )
}

fn lognormal_spread_undiscounted<T: Real>(
    model: EnergySpreadOptionModel,
    forwards: [T; 2],
    vols: [T; 2],
    times: [f64; 2],
    rho: T,
    strike: T,
    opt: OptionType,
) -> Result<T, EnergyError> {
    // Swapping the legs for negative strikes keeps b in (0, 1].
    let (i, j, k, opt) = if strike.val() < 0.0 {
        (1, 0, -strike, flipped(opt))
    } else {
        (0, 1, strike, opt)
    };
    let (f1, f2) = (forwards[i], forwards[j]);
    let (v1, v2) = (vols[i], vols[j]);
    let (t1, t2) = (times[i], times[j]);
    let a = f2 + k;
    let b = f2 / a;
    let sd = two_leg_std_dev(v1, b * v2, t1, t2, rho)?;
    // Both models reduce to the exchange option for a fixed zero strike.
    if model == EnergySpreadOptionModel::Kirk
        || (k.val() == 0.0 && !k.has_nonzero_derivative_lanes())
    {
        return Ok(black_undiscounted(opt, f1, a, sd));
    }
    if sd.val() <= 1e-14 {
        return Ok(vanilla_intrinsic(opt, f1 - f2 - k));
    }
    let log_m = (f1 / a).ln();
    let shift = (rho * v1 * t1.min(t2) - b * v2 * t2) * v2 / sd;
    let d1 = log_m / sd + sd * 0.5;
    let d2 = d1 - sd + (T::one() - b) * shift;
    let d3 = d2 - shift;
    let cp = if opt.is_call() { 1.0 } else { -1.0 };
    Ok((f1 * (d1 * cp).norm_cdf() - f2 * (d2 * cp).norm_cdf() - k * (d3 * cp).norm_cdf()) * cp)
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
                let mut realized_sum = T::zero();
                let mut live: Vec<LiveLeg<T>> = Vec::with_capacity(n_legs);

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

                    match src {
                        EnergyPriceSource::Known | EnergyPriceSource::Fixed => {
                            realized_sum += w_val;
                        }
                        EnergyPriceSource::Forecast => {
                            if !is_normal && conv.val() <= 0.0 {
                                return Err(EnergyError::InvalidPrice);
                            }
                            if fix_d < vol_reference {
                                return Err(EnergyError::InvalidTerms);
                            }
                            let t_fix = if fix_d == vol_reference {
                                0.0
                            } else {
                                vol_clock.year_fraction(vol_reference, fix_d, None, None)
                            };
                            if !t_fix.is_finite() || t_fix < 0.0 {
                                return Err(EnergyError::InvalidTerms);
                            }
                            let vol = volatility(l_idx, fix_d, t_fix, conv)?;
                            if !vol.all_lanes_finite() || vol.val() < 0.0 {
                                return Err(EnergyError::InvalidTerms);
                            }
                            if t_fix == 0.0
                                || (vol.val() == 0.0
                                    && (!is_normal || !vol.has_nonzero_derivative_lanes()))
                            {
                                realized_sum += w_val;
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

                let expected_spread = weighted_forwards
                    .iter()
                    .copied()
                    .fold(T::zero(), |a, b| a + b);
                let k_rem = k_conv - realized_sum;
                let live_legs = live.len();

                let unit_pv = match live_legs {
                    0 => df * vanilla_intrinsic(p.option_type, -k_rem),
                    1 => {
                        let l0 = live[0];
                        let w_abs = self.legs[l0.leg_idx].signed_weight.abs();
                        if is_normal {
                            let sd = l0.vol * (w_abs * l0.t_fix.sqrt());
                            df * bachelier_undiscounted(p.option_type, l0.signed_val, k_rem, sd)
                        } else if l0.signed_val.val() > 0.0 {
                            let sd = l0.vol * l0.t_fix.sqrt();
                            df * black_undiscounted(p.option_type, l0.signed_val, k_rem, sd)
                        } else {
                            // Payoff max(cp * (-|X| - k_rem), 0) == max((-cp) * (|X| - (-k_rem)), 0)
                            let sd = l0.vol * l0.t_fix.sqrt();
                            df * black_undiscounted(
                                flipped(p.option_type),
                                -l0.signed_val,
                                -k_rem,
                                sd,
                            )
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
                            bachelier_spread_option(
                                l0.signed_val,
                                -l1.signed_val,
                                k_rem,
                                nv0,
                                nv1,
                                rho * sgn,
                                df,
                                l0.t_fix,
                                l1.t_fix,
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
                                k_rem,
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
                                k_rem,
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
                            || 1.0 + 2.0 * r01.val() * r02.val() * r12.val()
                                - r01.val().powi(2)
                                - r02.val().powi(2)
                                - r12.val().powi(2)
                                < -1e-12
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
                            let mut var = T::zero();
                            for i in 0..3 {
                                let mut row = T::zero();
                                for j in 0..3 {
                                    row += rmat[i][j] * loads[j] * ls[i].t_fix.min(ls[j].t_fix);
                                }
                                var += loads[i] * row;
                            }
                            let fwd = l0.signed_val + l1.signed_val + l2.signed_val;
                            df * bachelier_undiscounted(
                                p.option_type,
                                fwd,
                                k_rem,
                                spread_std_dev(var)?,
                            )
                        } else {
                            df * lognormal_basket_undiscounted(
                                model,
                                [l0.signed_val, l1.signed_val, l2.signed_val],
                                [l0.vol, l1.vol, l2.vol],
                                [l0.t_fix, l1.t_fix, l2.t_fix],
                                rmat,
                                k_rem,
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
    k: T,
    opt: OptionType,
) -> Result<T, EnergyError> {
    let side = signed_vals.map(|v| usize::from(v.val() < 0.0));
    let mut means = [T::zero(); 2];
    for i in 0..N {
        means[side[i]] += signed_vals[i].abs();
    }
    let weights: [T; N] = std::array::from_fn(|i| signed_vals[i].abs() / means[side[i]]);
    let log_cov = |p: usize, q: usize| {
        if means[p].val() == 0.0 || means[q].val() == 0.0 {
            return T::zero();
        }
        let pairs = (0..N)
            .filter(|&i| side[i] == p)
            .flat_map(|i| (0..N).filter(|&j| side[j] == q).map(move |j| (i, j)));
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

    let [vp, vn] = [log_cov(0, 0), log_cov(1, 1)];
    if means[1].val() == 0.0 {
        return Ok(black_undiscounted(opt, means[0], k, spread_std_dev(vp)?));
    }
    if means[0].val() == 0.0 {
        return Ok(black_undiscounted(
            flipped(opt),
            means[1],
            -k,
            spread_std_dev(vn)?,
        ));
    }

    let cov = log_cov(0, 1);
    let limit = spread_std_dev(vp * vn)?;
    let rho = if limit.val() == 0.0 {
        T::zero()
    } else if cov.val().abs() > limit.val() {
        T::from_f64(cov.val().signum())
    } else {
        cov / limit
    };
    lognormal_spread_undiscounted(
        model,
        means,
        [spread_std_dev(vp)?, spread_std_dev(vn)?],
        [1.0; 2],
        rho,
        k,
        opt,
    )
}
