//! ISO 4217 currency catalog, OMG/QuantLib decimal rounding, `Money<T>`, and
//! immutable BFS shortest-path exchange-rate triangulation (`ExchangeRateBook<T>`).

use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::ops::{Mul, Neg};
use ql_ad::Real;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use thiserror::Error;

const POW10: [f64; 17] = [
    1.0e0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12,
    1.0e13, 1.0e14, 1.0e15, 1.0e16,
];

/// Errors produced by currency, rounding, money arithmetic, and exchange-rate lookup.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CurrencyError {
    #[error("rounding precision {0} exceeds maximum supported precision 16")]
    InvalidRoundingPrecision(u8),
    #[error("rounding digit {0} must lie in 0..=9")]
    InvalidRoundingDigit(u8),
    #[error("invalid currency specification: {0}")]
    InvalidCurrency(&'static str),
    #[error("money amount must be finite across all AD lanes")]
    NonFiniteAmount,
    #[error("currency mismatch: cannot combine {left} and {right} without an ExchangeRateBook")]
    CurrencyMismatch { left: String, right: String },
    #[error("division by zero or non-finite scalar in money arithmetic")]
    DivisionByZero,
    #[error("exchange rate must be finite and strictly positive")]
    InvalidRate,
    #[error("direct exchange rate quote must connect two distinct currencies (got {0})")]
    SameCurrency(String),
    #[error("exchange rate {rate_source}/{rate_target} is not applicable to {money_currency}")]
    InapplicableExchangeRate {
        rate_source: String,
        rate_target: String,
        money_currency: String,
    },
    #[error("exchange rates {first} and {second} share no common currency and cannot be chained")]
    UnchainableRates { first: String, second: String },
    #[error("no direct exchange rate available between {from} and {to}")]
    NoDirectRate { from: String, to: String },
    #[error("no exchange-rate path available from {from} to {to}")]
    DisconnectedCurrencies { from: String, to: String },
}

/// Decimal rounding modes matching C++ QuantLib `ql/math/rounding.hpp` (OMG specification).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RoundingType {
    /// Do not round; return the value unmodified.
    #[default]
    None,
    /// Round away from zero whenever any fractional digit exists past `precision`.
    Up,
    /// Truncate toward zero past `precision`.
    Down,
    /// Round away from zero when the next fractional digit is `>= digit` (standard half-away-from-zero when `digit == 5`).
    Closest,
    /// OMG Floor: positive values use `Closest`, negative values truncate toward zero (`Down`).
    Floor,
    /// OMG Ceiling: positive values truncate toward zero (`Down`), negative values use `Closest`.
    Ceiling,
}

/// Decimal rounding rule parameterized by mode, decimal `precision` (`0..=16`), and `digit` (`0..=9`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rounding {
    rounding_type: RoundingType,
    precision: u8,
    digit: u8,
}

impl Default for Rounding {
    fn default() -> Self {
        Self::none()
    }
}

impl Rounding {
    /// Unrounded pass-through rule (`RoundingType::None`).
    #[inline]
    pub const fn none() -> Self {
        Self {
            rounding_type: RoundingType::None,
            precision: 0,
            digit: 5,
        }
    }

    /// Checked constructor matching QuantLib `Rounding(precision, type, digit)`.
    pub const fn try_new(
        precision: u8,
        rounding_type: RoundingType,
        digit: u8,
    ) -> Result<Self, CurrencyError> {
        if precision > 16 {
            return Err(CurrencyError::InvalidRoundingPrecision(precision));
        }
        if digit > 9 {
            return Err(CurrencyError::InvalidRoundingDigit(digit));
        }
        Ok(Self {
            rounding_type,
            precision,
            digit,
        })
    }

    /// Construct a rounding rule with explicit precision, mode, and rounding digit (`0..=9`).
    pub const fn new(precision: u8, rounding_type: RoundingType, digit: u8) -> Self {
        assert!(precision <= 16, "rounding precision must be <= 16");
        assert!(digit <= 9, "rounding digit must be <= 9");
        Self {
            rounding_type,
            precision,
            digit,
        }
    }

    /// Closest rounding (`ClosestRounding(precision, 5)` in QuantLib).
    #[inline]
    pub const fn closest(precision: u8) -> Self {
        Self::new(precision, RoundingType::Closest, 5)
    }

    /// Upward magnitude rounding (`UpRounding(precision, 5)` in QuantLib).
    #[inline]
    pub const fn up(precision: u8) -> Self {
        Self::new(precision, RoundingType::Up, 5)
    }

    /// Downward truncation (`DownRounding(precision, 5)` in QuantLib).
    #[inline]
    pub const fn down(precision: u8) -> Self {
        Self::new(precision, RoundingType::Down, 5)
    }

    /// OMG floor truncation (`FloorTruncation(precision, 5)` in QuantLib).
    #[inline]
    pub const fn floor(precision: u8) -> Self {
        Self::new(precision, RoundingType::Floor, 5)
    }

    /// OMG ceiling truncation (`CeilingTruncation(precision, 5)` in QuantLib).
    #[inline]
    pub const fn ceiling(precision: u8) -> Self {
        Self::new(precision, RoundingType::Ceiling, 5)
    }

    #[inline]
    pub const fn rounding_type(&self) -> RoundingType {
        self.rounding_type
    }

    #[inline]
    pub const fn precision(&self) -> u8 {
        self.precision
    }

    #[inline]
    pub const fn rounding_digit(&self) -> u8 {
        self.digit
    }

    /// Round a scalar `f64` matching C++ QuantLib `Rounding::operator()` (`ql/math/rounding.cpp`).
    #[inline]
    pub fn round(&self, value: f64) -> f64 {
        if self.rounding_type == RoundingType::None || !value.is_finite() {
            return value;
        }
        let mult = POW10[usize::from(self.precision)];
        let neg = value < 0.0;
        let mut lvalue = value.abs() * mult;
        if !lvalue.is_finite() {
            return value;
        }
        let mod_val = lvalue.fract();
        lvalue -= mod_val;
        let threshold = f64::from(self.digit) / 10.0;
        match self.rounding_type {
            RoundingType::None => unreachable!(),
            RoundingType::Down => {}
            RoundingType::Up => {
                if mod_val != 0.0 {
                    lvalue += 1.0;
                }
            }
            RoundingType::Closest => {
                if mod_val >= threshold {
                    lvalue += 1.0;
                }
            }
            RoundingType::Floor => {
                if !neg && mod_val >= threshold {
                    lvalue += 1.0;
                }
            }
            RoundingType::Ceiling => {
                if neg && mod_val >= threshold {
                    lvalue += 1.0;
                }
            }
        }
        if neg { -(lvalue / mult) } else { lvalue / mult }
    }

    /// Apply rounding to an AD-generic `Real` scalar. `None` preserves AD derivatives; active
    /// rounding modes quantize to a piecewise-constant primal step.
    #[inline]
    pub fn round_real<T: Real>(&self, value: T) -> T {
        if self.rounding_type == RoundingType::None {
            value
        } else {
            T::from_f64(self.round(value.val()))
        }
    }
}

#[derive(Clone, Copy)]
struct InlineStr<const N: usize> {
    bytes: [u8; N],
    len: u8,
}

impl<const N: usize> InlineStr<N> {
    const fn from_static(s: &str) -> Self {
        let src = s.as_bytes();
        assert!(src.len() <= N, "inline string exceeds fixed capacity");
        let mut bytes = [0u8; N];
        let mut i = 0;
        while i < src.len() {
            bytes[i] = src[i];
            i += 1;
        }
        Self {
            bytes,
            len: src.len() as u8,
        }
    }

    fn try_from_str(s: &str, err: &'static str) -> Result<Self, CurrencyError> {
        let src = s.as_bytes();
        if src.len() > N {
            return Err(CurrencyError::InvalidCurrency(err));
        }
        let mut bytes = [0u8; N];
        bytes[..src.len()].copy_from_slice(src);
        Ok(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    #[inline]
    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..usize::from(self.len)])
            .expect("InlineStr contains valid UTF-8")
    }
}

impl<const N: usize> fmt::Debug for InlineStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(f)
    }
}

/// ISO 4217 currency specification value type matching QuantLib `ql/currency.hpp`.
///
/// Equality, ordering, and hashing use the canonical ISO currency code (`code()`), matching
/// `ExchangeRateManager` so currencies sharing a numeric code (such as `CNY` and `CNH`, both `156`)
/// remain distinct.
#[derive(Clone, Copy)]
pub struct Currency {
    name: InlineStr<40>,
    code: InlineStr<8>,
    numeric_code: u16,
    symbol: InlineStr<8>,
    fraction_symbol: InlineStr<4>,
    fractions_per_unit: u32,
    rounding: Rounding,
}

impl PartialEq for Currency {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.code.as_str() == other.code.as_str()
    }
}

impl Eq for Currency {}

impl PartialOrd for Currency {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Currency {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.code.as_str().cmp(other.code.as_str())
    }
}

impl Hash for Currency {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.code.as_str().hash(state);
    }
}

impl fmt::Debug for Currency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Currency")
            .field("code", &self.code())
            .field("numeric_code", &self.numeric_code)
            .field("name", &self.name())
            .field("symbol", &self.symbol())
            .field("fractions_per_unit", &self.fractions_per_unit)
            .field("rounding", &self.rounding)
            .finish()
    }
}

impl fmt::Display for Currency {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl Currency {
    const fn spec(
        name: &str,
        code: &str,
        numeric_code: u16,
        symbol: &str,
        fraction_symbol: &str,
        fractions_per_unit: u32,
        rounding: Rounding,
    ) -> Self {
        assert!(
            fractions_per_unit > 0,
            "fractions_per_unit must be positive"
        );
        Self {
            name: InlineStr::from_static(name),
            code: InlineStr::from_static(code),
            numeric_code,
            symbol: InlineStr::from_static(symbol),
            fraction_symbol: InlineStr::from_static(fraction_symbol),
            fractions_per_unit,
            rounding,
        }
    }

    /// Checked constructor for custom or bespoke currencies.
    pub fn try_new(
        name: &str,
        code: &str,
        numeric_code: u16,
        symbol: &str,
        fraction_symbol: &str,
        fractions_per_unit: u32,
        rounding: Rounding,
    ) -> Result<Self, CurrencyError> {
        if name.trim().is_empty() {
            return Err(CurrencyError::InvalidCurrency(
                "currency name must not be empty",
            ));
        }
        if code.is_empty()
            || code != code.trim()
            || code.len() > 8
            || !code.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return Err(CurrencyError::InvalidCurrency(
                "currency code must be 1..=8 trimmed ASCII alphanumeric characters",
            ));
        }
        if fractions_per_unit == 0 {
            return Err(CurrencyError::InvalidCurrency(
                "fractions_per_unit must be positive",
            ));
        }
        let upper = code.to_ascii_uppercase();
        Ok(Self {
            name: InlineStr::try_from_str(name, "currency name exceeds 40 UTF-8 bytes")?,
            code: InlineStr::try_from_str(&upper, "currency code exceeds 8 bytes")?,
            numeric_code,
            symbol: InlineStr::try_from_str(symbol, "currency symbol exceeds 8 UTF-8 bytes")?,
            fraction_symbol: InlineStr::try_from_str(
                fraction_symbol,
                "fraction symbol exceeds 4 UTF-8 bytes",
            )?,
            fractions_per_unit,
            rounding,
        })
    }

    #[inline]
    pub fn name(&self) -> &str {
        self.name.as_str()
    }

    #[inline]
    pub fn code(&self) -> &str {
        self.code.as_str()
    }

    #[inline]
    pub const fn numeric_code(&self) -> u16 {
        self.numeric_code
    }

    #[inline]
    pub fn symbol(&self) -> &str {
        self.symbol.as_str()
    }

    #[inline]
    pub fn fraction_symbol(&self) -> &str {
        self.fraction_symbol.as_str()
    }

    #[inline]
    pub const fn fractions_per_unit(&self) -> u32 {
        self.fractions_per_unit
    }

    #[inline]
    pub const fn rounding(&self) -> Rounding {
        self.rounding
    }

    /// Return a copy of this currency with a custom rounding convention.
    #[inline]
    pub const fn with_rounding(mut self, rounding: Rounding) -> Self {
        self.rounding = rounding;
        self
    }

    /// Number of decimal places implied by `fractions_per_unit` (e.g. `100 -> 2`, `1 -> 0`, `1000 -> 3`).
    #[inline]
    pub fn minor_unit_precision(&self) -> u8 {
        match self.fractions_per_unit {
            0 | 1 => 0,
            10 => 1,
            100 => 2,
            1_000 => 3,
            10_000 => 4,
            100_000 => 5,
            n => (f64::from(n).log10().round() as u8).min(16),
        }
    }

    /// Construct a `Money<T>` amount in this currency.
    #[inline]
    pub fn amount<T: Real>(self, value: T) -> Money<T> {
        Money::new(self, value)
    }

    // ---- Americas (`ql/currencies/america.cpp`) ----
    pub const USD: Self = Self::spec(
        "U.S. dollar",
        "USD",
        840,
        "$",
        "\u{00A2}",
        100,
        Rounding::none(),
    );
    pub const CAD: Self = Self::spec(
        "Canadian dollar",
        "CAD",
        124,
        "Can$",
        "",
        100,
        Rounding::none(),
    );
    pub const MXN: Self = Self::spec(
        "Mexican peso",
        "MXN",
        484,
        "Mex$",
        "",
        100,
        Rounding::none(),
    );
    pub const BRL: Self = Self::spec(
        "Brazilian real",
        "BRL",
        986,
        "R$",
        "",
        100,
        Rounding::none(),
    );
    pub const ARS: Self = Self::spec("Argentinian peso", "ARS", 32, "", "", 100, Rounding::none());
    pub const CLP: Self = Self::spec("Chilean peso", "CLP", 152, "Ch$", "", 100, Rounding::none());
    pub const COP: Self = Self::spec(
        "Colombian peso",
        "COP",
        170,
        "Col$",
        "",
        100,
        Rounding::none(),
    );
    pub const PEN: Self = Self::spec(
        "Peruvian nuevo sol",
        "PEN",
        604,
        "S/.",
        "",
        100,
        Rounding::none(),
    );

    // ---- Europe (`ql/currencies/europe.cpp`) ----
    pub const EUR: Self = Self::spec(
        "European Euro",
        "EUR",
        978,
        "",
        "",
        100,
        Rounding::closest(2),
    );
    pub const GBP: Self = Self::spec(
        "British pound sterling",
        "GBP",
        826,
        "\u{00A3}",
        "p",
        100,
        Rounding::none(),
    );
    pub const CHF: Self = Self::spec("Swiss franc", "CHF", 756, "SwF", "", 100, Rounding::none());
    pub const SEK: Self = Self::spec("Swedish krona", "SEK", 752, "kr", "", 100, Rounding::none());
    pub const NOK: Self = Self::spec(
        "Norwegian krone",
        "NOK",
        578,
        "NKr",
        "",
        100,
        Rounding::none(),
    );
    pub const DKK: Self = Self::spec("Danish krone", "DKK", 208, "Dkr", "", 100, Rounding::none());
    pub const PLN: Self = Self::spec("Polish zloty", "PLN", 985, "zl", "", 100, Rounding::none());
    pub const CZK: Self = Self::spec("Czech koruna", "CZK", 203, "Kc", "", 100, Rounding::none());
    pub const HUF: Self = Self::spec(
        "Hungarian forint",
        "HUF",
        348,
        "Ft",
        "",
        1,
        Rounding::none(),
    );
    pub const RON: Self = Self::spec(
        "Romanian new leu",
        "RON",
        946,
        "L",
        "",
        100,
        Rounding::none(),
    );
    pub const TRY: Self = Self::spec(
        "New Turkish lira",
        "TRY",
        949,
        "YTL",
        "",
        100,
        Rounding::none(),
    );
    pub const RUB: Self = Self::spec("Russian ruble", "RUB", 643, "", "", 100, Rounding::none());
    pub const ISK: Self = Self::spec(
        "Iceland krona",
        "ISK",
        352,
        "IKr",
        "",
        100,
        Rounding::none(),
    );

    // ---- Asia (`ql/currencies/asia.cpp`) ----
    pub const JPY: Self = Self::spec(
        "Japanese yen",
        "JPY",
        392,
        "\u{00A5}",
        "",
        100,
        Rounding::none(),
    );
    pub const CNY: Self = Self::spec("Chinese yuan", "CNY", 156, "Y", "", 100, Rounding::none());
    pub const CNH: Self = Self::spec(
        "Chinese yuan (Hong Kong)",
        "CNH",
        156,
        "CNH",
        "",
        100,
        Rounding::none(),
    );
    pub const HKD: Self = Self::spec(
        "Hong Kong dollar",
        "HKD",
        344,
        "HK$",
        "",
        100,
        Rounding::none(),
    );
    pub const SGD: Self = Self::spec(
        "Singapore dollar",
        "SGD",
        702,
        "S$",
        "",
        100,
        Rounding::none(),
    );
    pub const KRW: Self = Self::spec(
        "South-Korean won",
        "KRW",
        410,
        "W",
        "",
        100,
        Rounding::none(),
    );
    pub const TWD: Self = Self::spec(
        "Taiwan dollar",
        "TWD",
        901,
        "NT$",
        "",
        100,
        Rounding::none(),
    );
    pub const INR: Self = Self::spec("Indian rupee", "INR", 356, "Rs", "", 100, Rounding::none());
    pub const IDR: Self = Self::spec(
        "Indonesian Rupiah",
        "IDR",
        360,
        "Rp",
        "",
        100,
        Rounding::none(),
    );
    pub const MYR: Self = Self::spec(
        "Malaysian Ringgit",
        "MYR",
        458,
        "RM",
        "",
        100,
        Rounding::none(),
    );
    pub const PHP: Self = Self::spec(
        "Philippine peso",
        "PHP",
        608,
        "PHP",
        "",
        100,
        Rounding::none(),
    );
    pub const THB: Self = Self::spec("Thai baht", "THB", 764, "Bht", "", 100, Rounding::none());
    pub const ILS: Self = Self::spec(
        "Israeli shekel",
        "ILS",
        376,
        "NIS",
        "",
        100,
        Rounding::none(),
    );
    pub const SAR: Self = Self::spec("Saudi riyal", "SAR", 682, "SRls", "", 100, Rounding::none());
    pub const AED: Self = Self::spec(
        "United Arab Emirates dirham",
        "AED",
        784,
        "AED",
        "",
        100,
        Rounding::none(),
    );

    // ---- Oceania (`ql/currencies/oceania.cpp`) ----
    pub const AUD: Self = Self::spec(
        "Australian dollar",
        "AUD",
        36,
        "A$",
        "",
        100,
        Rounding::none(),
    );
    pub const NZD: Self = Self::spec(
        "New Zealand dollar",
        "NZD",
        554,
        "NZ$",
        "",
        100,
        Rounding::none(),
    );

    // ---- Africa (`ql/currencies/africa.cpp`) ----
    pub const ZAR: Self = Self::spec(
        "South-African rand",
        "ZAR",
        710,
        "R",
        "",
        100,
        Rounding::none(),
    );
    pub const BWP: Self = Self::spec("Botswanan pula", "BWP", 72, "P", "", 100, Rounding::none());

    /// Built-in ISO currency catalog covering Americas, Europe, Asia, Oceania, and Africa.
    pub const CATALOG: &'static [Self] = &[
        // Americas
        Self::USD,
        Self::CAD,
        Self::MXN,
        Self::BRL,
        Self::ARS,
        Self::CLP,
        Self::COP,
        Self::PEN,
        // Europe
        Self::EUR,
        Self::GBP,
        Self::CHF,
        Self::SEK,
        Self::NOK,
        Self::DKK,
        Self::PLN,
        Self::CZK,
        Self::HUF,
        Self::RON,
        Self::TRY,
        Self::RUB,
        Self::ISK,
        // Asia
        Self::JPY,
        Self::CNY,
        Self::CNH,
        Self::HKD,
        Self::SGD,
        Self::KRW,
        Self::TWD,
        Self::INR,
        Self::IDR,
        Self::MYR,
        Self::PHP,
        Self::THB,
        Self::ILS,
        Self::SAR,
        Self::AED,
        // Oceania
        Self::AUD,
        Self::NZD,
        // Africa
        Self::ZAR,
        Self::BWP,
    ];

    /// Slice of all built-in currencies in [`Self::CATALOG`].
    #[inline]
    pub const fn catalog() -> &'static [Self] {
        Self::CATALOG
    }

    /// Lookup a built-in currency by its ISO 4217 code (case-insensitive ASCII).
    pub fn from_code(code: &str) -> Option<Self> {
        let trimmed = code.trim();
        Self::CATALOG
            .iter()
            .copied()
            .find(|c| c.code().eq_ignore_ascii_case(trimmed))
    }
}

/// Cash amount in a specific [`Currency`], generic over `T: Real` (`f64`, `Dual`, `Dual2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Money<T: Real = f64> {
    currency: Currency,
    value: T,
}

impl<T: Real> Money<T> {
    /// Construct a finite cash amount (panics if any AD lane is non-finite; use [`Self::try_new`] for fallible construction).
    #[inline]
    pub fn new(currency: Currency, value: T) -> Self {
        Self::try_new(currency, value).expect("Money amount must have finite AD lanes")
    }

    /// Checked constructor rejecting `NaN` or infinite values/derivatives.
    #[inline]
    pub fn try_new(currency: Currency, value: T) -> Result<Self, CurrencyError> {
        if !value.all_lanes_finite() {
            return Err(CurrencyError::NonFiniteAmount);
        }
        Ok(Self { currency, value })
    }

    #[inline]
    pub const fn currency(&self) -> Currency {
        self.currency
    }

    #[inline]
    pub const fn value(&self) -> T {
        self.value
    }

    #[inline]
    pub const fn amount(&self) -> T {
        self.value
    }

    /// Round according to `self.currency().rounding()` (matching QuantLib `Money::rounded()`).
    #[inline]
    pub fn rounded(&self) -> Self {
        Self {
            currency: self.currency,
            value: self.currency.rounding().round_real(self.value),
        }
    }

    /// Quantize with an explicit [`Rounding`] rule.
    #[inline]
    pub fn round_with(&self, rounding: Rounding) -> Self {
        Self {
            currency: self.currency,
            value: rounding.round_real(self.value),
        }
    }

    /// Quantize to minor currency units (`1 / fractions_per_unit`) using `rounding_type`
    /// (or `currency.rounding()` when the currency already defines a non-`None` rule).
    #[inline]
    pub fn quantize_minor_units(&self, rounding_type: RoundingType) -> Self {
        let rule = if self.currency.rounding().rounding_type() != RoundingType::None {
            self.currency.rounding()
        } else {
            Rounding::new(self.currency.minor_unit_precision(), rounding_type, 5)
        };
        self.round_with(rule)
    }

    fn ensure_same_currency(&self, rhs: &Self) -> Result<(), CurrencyError> {
        if self.currency != rhs.currency {
            return Err(CurrencyError::CurrencyMismatch {
                left: self.currency.code().to_owned(),
                right: rhs.currency.code().to_owned(),
            });
        }
        Ok(())
    }

    /// Checked same-currency addition.
    pub fn checked_add(&self, rhs: &Self) -> Result<Self, CurrencyError> {
        self.ensure_same_currency(rhs)?;
        Self::try_new(self.currency, self.value + rhs.value)
    }

    /// Checked same-currency subtraction.
    pub fn checked_sub(&self, rhs: &Self) -> Result<Self, CurrencyError> {
        self.ensure_same_currency(rhs)?;
        Self::try_new(self.currency, self.value - rhs.value)
    }

    /// Checked scalar multiplication.
    pub fn checked_mul(&self, factor: T) -> Result<Self, CurrencyError> {
        if !factor.all_lanes_finite() {
            return Err(CurrencyError::NonFiniteAmount);
        }
        Self::try_new(self.currency, self.value * factor)
    }

    /// Checked scalar division.
    pub fn checked_div_scalar(&self, divisor: T) -> Result<Self, CurrencyError> {
        if !divisor.all_lanes_finite() || divisor.val() == 0.0 {
            return Err(CurrencyError::DivisionByZero);
        }
        Self::try_new(self.currency, self.value / divisor)
    }

    /// Checked dimensionless ratio of two same-currency amounts (`self / rhs`).
    pub fn checked_ratio(&self, rhs: &Self) -> Result<T, CurrencyError> {
        self.ensure_same_currency(rhs)?;
        if !rhs.value.all_lanes_finite() || rhs.value.val() == 0.0 {
            return Err(CurrencyError::DivisionByZero);
        }
        let r = self.value / rhs.value;
        r.all_lanes_finite()
            .then_some(r)
            .ok_or(CurrencyError::DivisionByZero)
    }

    /// Checked same-currency primal ordering.
    pub fn checked_cmp(&self, rhs: &Self) -> Result<Ordering, CurrencyError> {
        self.ensure_same_currency(rhs)?;
        if !self.value.val().is_finite() || !rhs.value.val().is_finite() {
            return Err(CurrencyError::NonFiniteAmount);
        }
        Ok(self.value.val().total_cmp(&rhs.value.val()))
    }

    /// Same-currency closeness check within absolute tolerance `tol`.
    pub fn close(&self, rhs: &Self, tol: f64) -> Result<bool, CurrencyError> {
        self.ensure_same_currency(rhs)?;
        Ok((self.value.val() - rhs.value.val()).abs() <= tol)
    }

    /// Convert to `target` currency via `book`, preserving exact `Dual`/`Dual2` AD derivatives.
    pub fn convert_to(
        &self,
        target: Currency,
        book: &ExchangeRateBook<T>,
    ) -> Result<Self, CurrencyError> {
        if self.currency == target {
            return Self::try_new(self.currency, self.value);
        }
        book.lookup(self.currency, target)?.exchange(self)
    }

    /// Convert to `target` currency via `book` and apply `target.rounding()` (matching QuantLib `convertTo`).
    pub fn convert_to_rounded(
        &self,
        target: Currency,
        book: &ExchangeRateBook<T>,
    ) -> Result<Self, CurrencyError> {
        Ok(self.convert_to(target, book)?.rounded())
    }

    /// Convert both `self` and `rhs` into `target` currency via `book` and add them.
    pub fn add_in(
        &self,
        rhs: &Self,
        target: Currency,
        book: &ExchangeRateBook<T>,
    ) -> Result<Self, CurrencyError> {
        let lhs_conv = self.convert_to(target, book)?;
        let rhs_conv = rhs.convert_to(target, book)?;
        lhs_conv.checked_add(&rhs_conv)
    }

    /// Convert both `self` and `rhs` into `target` currency via `book` and subtract `rhs` from `self`.
    pub fn sub_in(
        &self,
        rhs: &Self,
        target: Currency,
        book: &ExchangeRateBook<T>,
    ) -> Result<Self, CurrencyError> {
        let lhs_conv = self.convert_to(target, book)?;
        let rhs_conv = rhs.convert_to(target, book)?;
        lhs_conv.checked_sub(&rhs_conv)
    }

    /// Dimensionless cross-currency ratio `self / rhs` evaluated after converting `rhs` into `self.currency()`.
    pub fn ratio_via(&self, rhs: &Self, book: &ExchangeRateBook<T>) -> Result<T, CurrencyError> {
        let rhs_in_self = rhs.convert_to(self.currency, book)?;
        self.checked_ratio(&rhs_in_self)
    }

    /// Format quantized to minor units (`"{value:.prec$} {CODE}"`).
    pub fn format_minor_units(&self) -> String {
        let q = self.quantize_minor_units(RoundingType::Closest);
        let prec = if self.currency.rounding().rounding_type() != RoundingType::None {
            usize::from(self.currency.rounding().precision())
        } else {
            usize::from(self.currency.minor_unit_precision())
        };
        format!("{:.prec$} {}", q.value.val(), self.currency.code())
    }
}

impl<T: Real> Neg for Money<T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            currency: self.currency,
            value: -self.value,
        }
    }
}

impl<T: Real> Mul<T> for Money<T> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        Self::new(self.currency, self.value * rhs)
    }
}

impl<T: Real> fmt::Display for Money<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rounded = self.rounded();
        if self.currency.rounding().rounding_type() != RoundingType::None {
            let prec = usize::from(self.currency.rounding().precision());
            write!(f, "{:.prec$} {}", rounded.value.val(), self.currency.code())
        } else {
            write!(f, "{} {}", rounded.value.val(), self.currency.code())
        }
    }
}

/// Whether an [`ExchangeRate`] was quoted directly or triangulated across intermediate currencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExchangeRateType {
    Direct,
    Derived,
}

/// Exchange rate between `source` and `target` where 1 unit of `source` equals `rate` units of `target`.
#[derive(Debug, Clone)]
pub struct ExchangeRate<T: Real = f64> {
    source: Currency,
    target: Currency,
    rate: T,
    rate_type: ExchangeRateType,
    chain: Option<(Arc<Self>, Arc<Self>)>,
}

impl<T: Real> PartialEq for ExchangeRate<T> {
    fn eq(&self, other: &Self) -> bool {
        self.source == other.source
            && self.target == other.target
            && self.rate == other.rate
            && self.rate_type == other.rate_type
    }
}

impl<T: Real> ExchangeRate<T> {
    /// Create a `Direct` exchange rate (`1 source = rate target`), rejecting non-positive or non-finite rates.
    pub fn new(source: Currency, target: Currency, rate: T) -> Result<Self, CurrencyError> {
        if !rate.all_lanes_finite() || rate.val() <= 0.0 {
            return Err(CurrencyError::InvalidRate);
        }
        if source == target && (rate.val() - 1.0).abs() > 1e-15 {
            return Err(CurrencyError::InvalidRate);
        }
        Ok(Self {
            source,
            target,
            rate,
            rate_type: ExchangeRateType::Direct,
            chain: None,
        })
    }

    /// Identity exchange rate (`1 currency = 1 currency`) with zero AD derivatives.
    #[inline]
    pub fn identity(currency: Currency) -> Self {
        Self {
            source: currency,
            target: currency,
            rate: T::one(),
            rate_type: ExchangeRateType::Direct,
            chain: None,
        }
    }

    #[inline]
    pub const fn source(&self) -> Currency {
        self.source
    }

    #[inline]
    pub const fn target(&self) -> Currency {
        self.target
    }

    #[inline]
    pub const fn rate(&self) -> T {
        self.rate
    }

    #[inline]
    pub const fn rate_type(&self) -> ExchangeRateType {
        self.rate_type
    }

    /// Sub-rates used to derive this triangulated rate, if `rate_type == ExchangeRateType::Derived`.
    #[inline]
    pub fn chain_links(&self) -> Option<(&Self, &Self)> {
        self.chain.as_ref().map(|(a, b)| (a.as_ref(), b.as_ref()))
    }

    /// Reciprocal rate (`1 target = (1 / rate) source`), preserving AD derivatives.
    pub fn inverse(&self) -> Result<Self, CurrencyError> {
        let inv = T::one() / self.rate;
        if !inv.all_lanes_finite() || inv.val() <= 0.0 {
            return Err(CurrencyError::InvalidRate);
        }
        let chain = match &self.chain {
            Some((r1, r2)) => Some((Arc::new(r2.inverse()?), Arc::new(r1.inverse()?))),
            None => None,
        };
        Ok(Self {
            source: self.target,
            target: self.source,
            rate: inv,
            rate_type: self.rate_type,
            chain,
        })
    }

    /// Chain two exchange rates sharing an intermediate currency (matching `ql/exchangerate.cpp`),
    /// preserving full `Dual`/`Dual2` AD derivatives.
    pub fn chain(r1: &Self, r2: &Self) -> Result<Self, CurrencyError> {
        let (source, target, rate) = if r1.source == r2.source {
            (r1.target, r2.target, r2.rate / r1.rate)
        } else if r1.source == r2.target {
            (r1.target, r2.source, T::one() / (r1.rate * r2.rate))
        } else if r1.target == r2.source {
            (r1.source, r2.target, r1.rate * r2.rate)
        } else if r1.target == r2.target {
            (r1.source, r2.source, r1.rate / r2.rate)
        } else {
            return Err(CurrencyError::UnchainableRates {
                first: format!("{}/{}", r1.source, r1.target),
                second: format!("{}/{}", r2.source, r2.target),
            });
        };
        if !rate.all_lanes_finite() || rate.val() <= 0.0 {
            return Err(CurrencyError::InvalidRate);
        }
        Ok(Self {
            source,
            target,
            rate,
            rate_type: ExchangeRateType::Derived,
            chain: Some((Arc::new(r1.clone()), Arc::new(r2.clone()))),
        })
    }

    /// Apply this exchange rate to `amount` (accepting either `source` or `target` currency,
    /// matching QuantLib `ExchangeRate::exchange` while preserving AD derivatives).
    pub fn exchange(&self, amount: &Money<T>) -> Result<Money<T>, CurrencyError> {
        if !amount.value().all_lanes_finite() {
            return Err(CurrencyError::NonFiniteAmount);
        }
        if amount.currency() == self.source {
            Money::try_new(self.target, amount.value() * self.rate)
        } else if amount.currency() == self.target {
            Money::try_new(self.source, amount.value() / self.rate)
        } else {
            Err(CurrencyError::InapplicableExchangeRate {
                rate_source: self.source.code().to_owned(),
                rate_target: self.target.code().to_owned(),
                money_currency: amount.currency().code().to_owned(),
            })
        }
    }
}

/// Builder for an immutable [`ExchangeRateBook`].
#[derive(Debug, Clone)]
pub struct ExchangeRateBookBuilder<T: Real = f64> {
    direct_pairs: BTreeMap<(Currency, Currency), ExchangeRate<T>>,
}

impl<T: Real> Default for ExchangeRateBookBuilder<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Real> ExchangeRateBookBuilder<T> {
    pub fn new() -> Self {
        Self {
            direct_pairs: BTreeMap::new(),
        }
    }

    /// Insert or update a direct exchange rate. If a quote for the unordered pair already exists,
    /// the latest rate added takes precedence (matching QuantLib `ExchangeRateManager::add`).
    pub fn add(&mut self, rate: ExchangeRate<T>) -> Result<&mut Self, CurrencyError> {
        if !rate.rate().all_lanes_finite() || rate.rate().val() <= 0.0 {
            return Err(CurrencyError::InvalidRate);
        }
        if rate.source() == rate.target() {
            return Err(CurrencyError::SameCurrency(rate.source().code().to_owned()));
        }
        let direct = ExchangeRate::new(rate.source(), rate.target(), rate.rate())?;
        let key = canonical_pair(direct.source(), direct.target());
        self.direct_pairs.insert(key, direct);
        Ok(self)
    }

    /// Convenience helper to validate and insert `(source, target, rate)`.
    pub fn add_quote(
        &mut self,
        source: Currency,
        target: Currency,
        rate: T,
    ) -> Result<&mut Self, CurrencyError> {
        self.add(ExchangeRate::new(source, target, rate)?)
    }

    /// Freeze into an immutable [`ExchangeRateBook`] with pre-sorted deterministic adjacency lists.
    pub fn build(self) -> Result<ExchangeRateBook<T>, CurrencyError> {
        let mut adjacency: BTreeMap<Currency, Vec<(Currency, ExchangeRate<T>)>> = BTreeMap::new();
        for rate in self.direct_pairs.values() {
            let fwd = ExchangeRate::new(rate.source(), rate.target(), rate.rate())?;
            let rev = fwd.inverse()?;
            adjacency
                .entry(rate.source())
                .or_default()
                .push((rate.target(), fwd));
            adjacency
                .entry(rate.target())
                .or_default()
                .push((rate.source(), rev));
        }
        for neighbors in adjacency.values_mut() {
            neighbors.sort_by_key(|(a, _)| *a);
        }
        Ok(ExchangeRateBook {
            direct_pairs: self.direct_pairs,
            adjacency,
        })
    }
}

#[inline]
fn canonical_pair(a: Currency, b: Currency) -> (Currency, Currency) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Immutable snapshot currency graph performing deterministic BFS shortest-path triangulation.
///
/// Replaces QuantLib's global mutable `ExchangeRateManager::instance()` singleton with an explicit,
/// thread-safe value that preserves 1st- and 2nd-order `Dual`/`Dual2` AD derivatives across
/// arbitrary multi-hop cross-rate chains.
#[derive(Debug, Clone)]
pub struct ExchangeRateBook<T: Real = f64> {
    direct_pairs: BTreeMap<(Currency, Currency), ExchangeRate<T>>,
    adjacency: BTreeMap<Currency, Vec<(Currency, ExchangeRate<T>)>>,
}

impl<T: Real> Default for ExchangeRateBook<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: Real> ExchangeRateBook<T> {
    pub fn empty() -> Self {
        Self {
            direct_pairs: BTreeMap::new(),
            adjacency: BTreeMap::new(),
        }
    }

    pub fn builder() -> ExchangeRateBookBuilder<T> {
        ExchangeRateBookBuilder::new()
    }

    /// Build an immutable book from an iterator of direct [`ExchangeRate`]s.
    pub fn from_rates(
        rates: impl IntoIterator<Item = ExchangeRate<T>>,
    ) -> Result<Self, CurrencyError> {
        let mut builder = ExchangeRateBookBuilder::new();
        for rate in rates {
            builder.add(rate)?;
        }
        builder.build()
    }

    /// Return a new book with one additional (or updated) direct exchange rate.
    pub fn with_rate(&self, rate: ExchangeRate<T>) -> Result<Self, CurrencyError> {
        let mut builder = ExchangeRateBookBuilder {
            direct_pairs: self.direct_pairs.clone(),
        };
        builder.add(rate)?;
        builder.build()
    }

    /// Number of direct currency-pair quotes stored in this book.
    #[inline]
    pub fn len(&self) -> usize {
        self.direct_pairs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.direct_pairs.is_empty()
    }

    /// Lookup only a `Direct` quote (or identity when `source == target`), oriented from `source` to `target`.
    pub fn lookup_direct(
        &self,
        source: Currency,
        target: Currency,
    ) -> Result<ExchangeRate<T>, CurrencyError> {
        if source == target {
            return Ok(ExchangeRate::identity(source));
        }
        let key = canonical_pair(source, target);
        let Some(stored) = self.direct_pairs.get(&key) else {
            return Err(CurrencyError::NoDirectRate {
                from: source.code().to_owned(),
                to: target.code().to_owned(),
            });
        };
        if stored.source() == source {
            Ok(stored.clone())
        } else {
            stored.inverse()
        }
    }

    /// Lookup an exchange rate with explicit mode (`Direct` only vs `Derived` triangulation allowed).
    pub fn lookup_with_type(
        &self,
        source: Currency,
        target: Currency,
        rate_type: ExchangeRateType,
    ) -> Result<ExchangeRate<T>, CurrencyError> {
        match rate_type {
            ExchangeRateType::Direct => self.lookup_direct(source, target),
            ExchangeRateType::Derived => self.lookup(source, target),
        }
    }

    /// Lookup an exchange rate from `source` to `target`, preferring a `Direct` quote and otherwise
    /// triangulating along the deterministic lexicographically-ordered BFS shortest path.
    pub fn lookup(
        &self,
        source: Currency,
        target: Currency,
    ) -> Result<ExchangeRate<T>, CurrencyError> {
        if source == target {
            return Ok(ExchangeRate::identity(source));
        }
        if let Ok(direct) = self.lookup_direct(source, target) {
            return Ok(direct);
        }
        let mut visited = BTreeSet::new();
        visited.insert(source);
        let mut queue = VecDeque::new();
        queue.push_back(source);
        let mut parent: BTreeMap<Currency, (Currency, ExchangeRate<T>)> = BTreeMap::new();

        while let Some(curr) = queue.pop_front() {
            let Some(neighbors) = self.adjacency.get(&curr) else {
                continue;
            };
            for (next, step_rate) in neighbors {
                if !visited.insert(*next) {
                    continue;
                }
                parent.insert(*next, (curr, step_rate.clone()));
                if *next == target {
                    let mut steps = Vec::new();
                    let mut cursor = target;
                    while cursor != source {
                        let (prev_ccy, edge) = parent
                            .remove(&cursor)
                            .expect("BFS parent chain is complete");
                        steps.push(edge);
                        cursor = prev_ccy;
                    }
                    steps.reverse();
                    let mut iter = steps.into_iter();
                    let mut acc = iter.next().expect("non-empty BFS path");
                    for edge in iter {
                        acc = ExchangeRate::chain(&acc, &edge)?;
                    }
                    return Ok(acc);
                }
                queue.push_back(*next);
            }
        }

        Err(CurrencyError::DisconnectedCurrencies {
            from: source.code().to_owned(),
            to: target.code().to_owned(),
        })
    }

    /// Convert `money` into `target` currency using [`Self::lookup`].
    pub fn convert(&self, money: &Money<T>, target: Currency) -> Result<Money<T>, CurrencyError> {
        money.convert_to(target, self)
    }
}
