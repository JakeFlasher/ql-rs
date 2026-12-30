//! Global IBOR, overnight RFR, and SIFMA/BMA municipal swap index presets.
use super::{IndexKind, RateIndex, RateIndexError, next_wednesday, previous_wednesday};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter,
    EuropeanMarket, Period, Schedule, ScheduleBuilder, TimeError,
};
use std::ops::Deref;
use std::sync::Arc;

impl RateIndex {
    // --- Overnight RFR & interbank overnight indices ---

    /// Australia Overnight Index Average (AONIA), RBA overnight cash-market calendar.
    pub fn aonia() -> Self {
        Self::named_on(
            "AONIA",
            BitsetCalendar::australia_cash_rate(),
            1,
            DayCounter::Act365Fixed,
        )
    }

    /// Canadian Overnight Repo Rate Average (CORRA), Bank of Canada.
    pub fn corra() -> Self {
        Self::named_on(
            "CORRA",
            BitsetCalendar::canada_settlement(),
            1,
            DayCounter::Act365Fixed,
        )
    }

    /// Brazilian Interbank Deposit Certificate (BRL-CDI), compounded annually on Business/252.
    pub fn cdi() -> Self {
        let cal = Arc::new(BitsetCalendar::brazil_settlement());
        let dc = DayCounter::Business252(Arc::clone(&cal));
        let mut idx = Self::overnight("CDI", cal, 0, 1, dc).expect("valid CDI convention");
        idx.kind = IndexKind::ExponentialAnnual;
        idx
    }

    /// Korea Overnight Financing Repo Rate (KOFR), published on South Korean settlement days.
    pub fn kofr() -> Self {
        Self::named_on(
            "KOFR",
            BitsetCalendar::south_korea_settlement(),
            1,
            DayCounter::Act365Fixed,
        )
    }

    /// Singapore Overnight Rate Average (SORA), Monetary Authority of Singapore.
    pub fn sora() -> Self {
        Self::named_on(
            "SORA",
            BitsetCalendar::singapore_sgx(),
            1,
            DayCounter::Act365Fixed,
        )
    }

    /// Swedish krona Short-Term Rate (SWESTR), Sveriges Riksbank.
    pub fn swestr() -> Self {
        Self::named_on(
            "SWESTR",
            BitsetCalendar::european(EuropeanMarket::Sweden),
            1,
            DayCounter::Act360,
        )
    }

    /// Denmark Short-Term Rate (DESTR), Danmarks Nationalbank.
    pub fn destr() -> Self {
        Self::named_on(
            "DESTR",
            BitsetCalendar::european(EuropeanMarket::Denmark),
            1,
            DayCounter::Act360,
        )
    }

    /// Historical Euro Overnight Index Average (EONIA), ECB same-day TARGET2 fixing.
    pub fn eonia() -> Self {
        Self::named_on("EONIA", BitsetCalendar::target(), 0, DayCounter::Act360)
    }

    // --- Historical ICE / BBA LIBOR indices ---

    fn libor_term(
        name: &str,
        tenor: Period,
        fixing_days: u32,
        dc: DayCounter,
        financial_center: Option<BitsetCalendar>,
    ) -> Result<Self, RateIndexError> {
        let (convention, eom) = match tenor {
            Period::Weeks(_) => (Bdc::Following, false),
            Period::Months(_) | Period::Years(_) => (Bdc::ModifiedFollowing, true),
            _ => return Err(RateIndexError::InvalidConvention),
        };
        let idx = Self::ibor(
            name,
            tenor,
            Arc::new(BitsetCalendar::uk_settlement()),
            fixing_days,
            convention,
            eom,
            dc,
        )?;
        match financial_center {
            Some(center) => idx.with_financial_center(&center),
            None => Ok(idx),
        }
    }

    /// Historical GBP LIBOR: same-day London settlement, Actual/365 (Fixed), end-of-month roll.
    pub fn gbp_libor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::libor_term("GBP-LIBOR", tenor, 0, DayCounter::Act365Fixed, None)
    }

    /// Historical CHF LIBOR: two London business days, then London + Switzerland joint roll.
    pub fn chf_libor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::libor_term(
            "CHF-LIBOR",
            tenor,
            2,
            DayCounter::Act360,
            Some(BitsetCalendar::switzerland()),
        )
    }

    /// Historical JPY LIBOR: two London business days, then London + Tokyo joint roll.
    pub fn jpy_libor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::libor_term(
            "JPY-LIBOR",
            tenor,
            2,
            DayCounter::Act360,
            Some(BitsetCalendar::japan()),
        )
    }

    /// Historical CAD LIBOR: same-day London fixing adjusted onto London + Canada settlement.
    pub fn cad_libor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::libor_term(
            "CAD-LIBOR",
            tenor,
            0,
            DayCounter::Act365Fixed,
            Some(BitsetCalendar::canada_settlement()),
        )
    }

    // --- Global domestic / regional IBOR indices ---

    fn domestic_ibor_with_on(
        name: &str,
        tenor: Period,
        cal: BitsetCalendar,
        term_fixing_days: u32,
        dc: DayCounter,
    ) -> Result<Self, RateIndexError> {
        let cal = Arc::new(cal);
        if tenor == Period::Days(1) {
            return Self::overnight(name, cal, 0, 0, dc);
        }
        Self::ibor(
            name,
            tenor,
            cal,
            term_fixing_days,
            Bdc::ModifiedFollowing,
            false,
            dc,
        )
    }

    /// Australian Bank Bill Swap Rate (BBSW): T+0 Sydney settlement, half-month modified following, EOM.
    pub fn bbsw(tenor: Period) -> Result<Self, RateIndexError> {
        if matches!(tenor, Period::Days(_)) {
            return Err(RateIndexError::InvalidConvention);
        }
        Self::ibor(
            "BBSW",
            tenor,
            Arc::new(BitsetCalendar::australia_settlement()),
            0,
            Bdc::HalfMonthModifiedFollowing,
            true,
            DayCounter::Act365Fixed,
        )
    }

    /// Canadian Dollar Offered Rate (CDOR): T+0 Canadian settlement, modified following, no EOM.
    pub fn cdor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::ibor(
            "CDOR",
            tenor,
            Arc::new(BitsetCalendar::canada_settlement()),
            0,
            Bdc::ModifiedFollowing,
            false,
            DayCounter::Act365Fixed,
        )
    }

    /// Shanghai Interbank Offered Rate (SHIBOR): China interbank calendar, T+0 for O/N and T+1 for term.
    pub fn shibor(tenor: Period) -> Result<Self, RateIndexError> {
        let cal = Arc::new(BitsetCalendar::china_ib());
        if tenor == Period::Days(1) {
            return Self::overnight("SHIBOR", cal, 0, 0, DayCounter::Act360);
        }
        let convention = match tenor {
            Period::Days(_) | Period::Weeks(_) => Bdc::Following,
            Period::Months(_) | Period::Years(_) => Bdc::ModifiedFollowing,
            _ => return Err(RateIndexError::InvalidConvention),
        };
        Self::ibor(
            "SHIBOR",
            tenor,
            cal,
            1,
            convention,
            false,
            DayCounter::Act360,
        )
    }

    /// Tokyo Interbank Offered Rate (TIBOR): T+2 Japan settlement, Actual/365 (Fixed), no EOM.
    pub fn tibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::ibor(
            "TIBOR",
            tenor,
            Arc::new(BitsetCalendar::japan()),
            2,
            Bdc::ModifiedFollowing,
            false,
            DayCounter::Act365Fixed,
        )
    }

    /// HKD HIBOR has same-day value and Actual/365 (Fixed). HKAB specifies
    /// Following through two weeks and a business month-end roll for month tenors.
    pub fn hibor(tenor: Period) -> Result<Self, RateIndexError> {
        let mut fixing = BitsetCalendar::hong_kong_hkex();
        fixing.name = Arc::from("HKD HIBOR fixing");
        // HKMA daily fixings omit these severe-weather dates even though HKEX traded.
        for (month, day) in [(8, 5), (9, 8), (9, 24)] {
            fixing
                .add_holiday(Date::from_ymd(2025, month, day)?)
                .map_err(|_| RateIndexError::InvalidConvention)?;
        }
        let mut index =
            Self::domestic_ibor_with_on("HIBOR", tenor, fixing, 0, DayCounter::Act365Fixed)?;
        // A missing print does not defer a maturing interbank payment via RTGS.
        index.joint = Some(Arc::new(BitsetCalendar::hong_kong_settlement()));
        if matches!(tenor, Period::Weeks(1 | 2)) {
            index.convention = Bdc::Following;
        }
        index.eom = matches!(tenor, Period::Months(_) | Period::Years(_));
        Ok(index)
    }

    /// Singapore Interbank Offered Rate (SIBOR): T+2 Singapore settlement, Actual/365 (Fixed).
    pub fn sibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::ibor(
            "SIBOR",
            tenor,
            Arc::new(BitsetCalendar::singapore_sgx()),
            2,
            Bdc::ModifiedFollowing,
            false,
            DayCounter::Act365Fixed,
        )
    }

    /// Kuala Lumpur Interbank Offered Rate (KLIBOR): T+0 Malaysian settlement, Actual/365 (Fixed).
    pub fn klibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::domestic_ibor_with_on(
            "KLIBOR",
            tenor,
            BitsetCalendar::malaysia_klse(),
            0,
            DayCounter::Act365Fixed,
        )
    }

    /// Thai Baht Interest Rate Fixing (THBFIX): T+2 Thailand, modified following, EOM, Actual/365 (Fixed).
    pub fn thbfix(tenor: Period) -> Result<Self, RateIndexError> {
        Self::ibor(
            "THBFIX",
            tenor,
            Arc::new(BitsetCalendar::thailand_set()),
            2,
            Bdc::ModifiedFollowing,
            true,
            DayCounter::Act365Fixed,
        )
    }

    /// Bangkok Interbank Offered Rate (BIBOR): T+2 Thailand, weekly Following / monthly+ ModifiedFollowing & EOM.
    pub fn bibor(tenor: Period) -> Result<Self, RateIndexError> {
        let (convention, eom) = match tenor {
            Period::Weeks(_) => (Bdc::Following, false),
            Period::Months(_) | Period::Years(_) => (Bdc::ModifiedFollowing, true),
            _ => return Err(RateIndexError::InvalidConvention),
        };
        Self::ibor(
            "BIBOR",
            tenor,
            Arc::new(BitsetCalendar::thailand_set()),
            2,
            convention,
            eom,
            DayCounter::Act365Fixed,
        )
    }

    /// Warsaw Interbank Offered Rate (WIBOR): Polish settlement calendar, T+0 O/N or T+2 term, Actual/365 (Fixed).
    pub fn wibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::domestic_ibor_with_on(
            "WIBOR",
            tenor,
            BitsetCalendar::european(EuropeanMarket::PolishSettlement),
            2,
            DayCounter::Act365Fixed,
        )
    }

    /// Prague Interbank Offered Rate (PRIBOR): Czech calendar, T+0 O/N or T+2 term, Actual/360.
    pub fn pribor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::domestic_ibor_with_on(
            "PRIBOR",
            tenor,
            BitsetCalendar::czech_settlement(),
            2,
            DayCounter::Act360,
        )
    }

    /// Romanian Interbank Offered Rate (ROBOR): Romanian public calendar, T+0 O/N or T+2 term, Actual/360.
    pub fn robor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::domestic_ibor_with_on(
            "ROBOR",
            tenor,
            BitsetCalendar::european(EuropeanMarket::RomanianPublic),
            2,
            DayCounter::Act360,
        )
    }

    /// Budapest Interbank Offered Rate (BUBOR). VIBER banking days, T+0 O/N or T+2 term, Actual/360.
    pub fn bubor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::domestic_ibor_with_on(
            "BUBOR",
            tenor,
            BitsetCalendar::european(EuropeanMarket::Hungary),
            2,
            DayCounter::Act360,
        )
    }

    /// Norwegian Interbank Offered Rate (NIBOR): T+2 Norway calendar, modified following, no EOM, Actual/360.
    pub fn nibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::ibor(
            "NIBOR",
            tenor,
            Arc::new(BitsetCalendar::european(EuropeanMarket::Norway)),
            2,
            Bdc::ModifiedFollowing,
            false,
            DayCounter::Act360,
        )
    }

    /// Copenhagen Interbank Offered Rate (CIBOR): T+2 Denmark calendar, modified following, no EOM, Actual/360.
    pub fn cibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::ibor(
            "CIBOR",
            tenor,
            Arc::new(BitsetCalendar::european(EuropeanMarket::Denmark)),
            2,
            Bdc::ModifiedFollowing,
            false,
            DayCounter::Act360,
        )
    }

    /// Stockholm Interbank Offered Rate (STIBOR): Sweden calendar, T+0 O/N or T+2 term, Actual/360.
    pub fn stibor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::domestic_ibor_with_on(
            "STIBOR",
            tenor,
            BitsetCalendar::european(EuropeanMarket::Sweden),
            2,
            DayCounter::Act360,
        )
    }

    /// SIFMA / Bond Market Association (BMA) Municipal Swap Index: weekly Wednesday reset
    /// (first US government bond business day on or after Wednesday) and Thursday effective date.
    pub fn bma() -> Self {
        BmaIndex::new().into_rate_index()
    }

    /// Alias for [`Self::bma`] under its SIFMA Municipal Swap Index name.
    pub fn sifma() -> Self {
        BmaIndex::sifma().into_rate_index()
    }
}

/// Bond Market Association / SIFMA Municipal Swap Index (`ql/indexes/bmaindex.cpp`).
///
/// Resets weekly on Wednesdays (or the first open US government-bond business day if Wednesday
/// is a holiday), settles one business day later (typically Thursday), and matures one business
/// day after the following Wednesday on an Actual/Actual (ISDA) day-count basis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BmaIndex(RateIndex);

impl Default for BmaIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl BmaIndex {
    pub fn new() -> Self {
        Self::named("BMA", Arc::new(BitsetCalendar::us_government_bond()))
    }

    pub fn sifma() -> Self {
        Self::named("SIFMA", Arc::new(BitsetCalendar::us_government_bond()))
    }

    pub fn with_calendar(
        name: impl Into<String>,
        calendar: Arc<BitsetCalendar>,
    ) -> Result<Self, RateIndexError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(RateIndexError::InvalidConvention);
        }
        Ok(Self::named(name, calendar))
    }

    fn named(name: impl Into<String>, calendar: Arc<BitsetCalendar>) -> Self {
        Self(RateIndex {
            name: name.into(),
            tenor: Period::Weeks(1),
            fixing: calendar,
            joint: None,
            fixing_days: 1,
            publication_days: 0,
            convention: Bdc::Following,
            eom: false,
            dc: DayCounter::ActActIsda,
            kind: IndexKind::Bma,
        })
    }

    pub fn as_rate_index(&self) -> &RateIndex {
        &self.0
    }

    pub fn into_rate_index(self) -> RateIndex {
        self.0
    }

    /// Weekly Wednesday fixing schedule covering `[previous_wednesday(start), next_wednesday(end)]`
    /// adjusted with `Following` on the index fixing calendar, matching `QuantLib::BMAIndex::fixingSchedule`.
    pub fn fixing_schedule(&self, start: Date, end: Date) -> Result<Schedule, RateIndexError> {
        if start > end {
            return Err(RateIndexError::Calendar(TimeError::InvalidSchedule(
                "effective date follows termination",
            )));
        }
        Ok(ScheduleBuilder::new(
            previous_wednesday(start)?,
            next_wednesday(end)?,
            Period::Weeks(1),
            Arc::clone(&self.0.fixing),
        )
        .convention(Bdc::Following)
        .rule(DateGenerationRule::Forward)
        .try_build()?)
    }
}

impl Deref for BmaIndex {
    type Target = RateIndex;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<BmaIndex> for RateIndex {
    fn from(bma: BmaIndex) -> Self {
        bma.0
    }
}
