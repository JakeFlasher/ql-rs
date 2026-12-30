//! Standard physical conversions for dated energy contracts. Only like
//! dimensions convert: oil density or a fuel's heat rate is not a unit.
use super::{
    DatedCommodityPrices, EnergyError, EnergyExtrapolation, EnergyFixings, EnergyIndex, EnergyUnit,
    EnergyUnitPrice, market::label,
};
use ql_ad::{Real, TapeScope};
use ql_time::Date;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StandardCommodityUnit {
    Native(EnergyUnit),
    /// The petroleum quote code MB: one **thousand** barrels.
    ThousandBarrels,
    Kilolitre,
    TokyoKilolitre,
    Kilogram,
    Gram,
    /// Pound avoirdupois.
    Pound,
    /// 2,000 pounds avoirdupois.
    ShortTon,
    /// 2,240 pounds avoirdupois.
    LongTon,
    TroyOunce,
    /// One million International Table Btu (1,055,055,852.62 J).
    MmbtuIt,
    /// US therm (105,480,400 J), not an EC therm.
    UsTherm,
}
impl From<EnergyUnit> for StandardCommodityUnit {
    fn from(u: EnergyUnit) -> Self {
        Self::Native(u)
    }
}
impl StandardCommodityUnit {
    /// Dimension tag and exact integer physical scale (nanolitres, 100-nanograms, centijoules).
    fn scale(self) -> (u8, f64) {
        match self {
            Self::Native(u) => u.scale(),
            Self::ThousandBarrels => (0, 158_987_294_928_000.),
            Self::Kilolitre | Self::TokyoKilolitre => (0, 1_000_000_000_000.),
            Self::Kilogram => (1, 10_000_000_000.),
            Self::Gram => (1, 10_000_000.),
            Self::Pound => (1, 4_535_923_700.),
            Self::ShortTon => (1, 9_071_847_400_000.),
            Self::LongTon => (1, 10_160_469_088_000.),
            Self::TroyOunce => (1, 311_034_768.),
            Self::MmbtuIt => (2, 105_505_585_262.),
            Self::UsTherm => (2, 10_548_040_000.),
        }
    }
    /// Number of target units in one unit of self.
    pub fn units_in(self, target: Self) -> Result<f64, EnergyError> {
        let (a, x) = self.scale();
        let (b, y) = target.scale();
        if a == b {
            Ok(x / y)
        } else {
            Err(EnergyError::IncompatibleUnits)
        }
    }
    /// Multiplier for a money quote per self to a quote per target. No FX.
    pub fn price_factor_in(self, target: Self) -> Result<f64, EnergyError> {
        target.units_in(self)
    }
    pub fn quantity_in<T: Real>(self, quantity: T, target: Self) -> Result<T, EnergyError> {
        TapeScope::rollback_on_err(|| scaled(quantity, self.units_in(target)?))
    }
    pub fn price_in<T: Real>(self, price: T, target: Self) -> Result<T, EnergyError> {
        TapeScope::rollback_on_err(|| scaled(price, self.price_factor_in(target)?))
    }
    /// Normalize a dated leg's fixed price or basis to a native quote unit.
    /// Currency is metadata here: the amount is not converted into another currency.
    pub fn unit_price<T: Real>(
        self,
        amount: T,
        currency: impl Into<String>,
        unit: EnergyUnit,
    ) -> Result<EnergyUnitPrice<T>, EnergyError> {
        let currency = currency.into();
        if !label(&currency) {
            return Err(EnergyError::InvalidFx);
        }
        Ok(EnergyUnitPrice {
            amount: self.price_in(amount, unit.into())?,
            currency,
            unit,
        })
    }
}
fn scaled<T: Real>(v: T, f: f64) -> Result<T, EnergyError> {
    let x = v * f;
    if v.all_lanes_finite() && x.all_lanes_finite() && (x.val() != 0. || v.val() == 0.) {
        Ok(x)
    } else {
        Err(EnergyError::InvalidValue)
    }
}
impl<T: Real> DatedCommodityPrices<T> {
    /// Normalize the quoted levels (already in index currency) before
    /// building the usual dated curve; the resulting index identity is intact.
    pub fn from_price_unit(
        index: EnergyIndex,
        quoted_unit: StandardCommodityUnit,
        dates: Vec<Date>,
        mut levels: Vec<T>,
        outside: EnergyExtrapolation,
    ) -> Result<Self, EnergyError> {
        TapeScope::rollback_on_err(|| {
            let f = quoted_unit.price_factor_in(index.unit().into())?;
            for x in &mut levels {
                *x = scaled(*x, f)?;
            }
            Self::new(index, dates, levels, outside)
        })
    }
}
impl EnergyFixings {
    /// Published fixings quoted per the given unit, in the index currency.
    pub fn from_price_unit(
        index: EnergyIndex,
        quoted_unit: StandardCommodityUnit,
        mut values: Vec<(Date, f64)>,
    ) -> Result<Self, EnergyError> {
        let f = quoted_unit.price_factor_in(index.unit().into())?;
        for (_, x) in &mut values {
            *x = scaled(*x, f)?;
        }
        Self::new(index, values)
    }
}
