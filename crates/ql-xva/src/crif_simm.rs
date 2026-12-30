//! ISDA SIMM (2.6, 2.7+2412, 2.8+2512) CRIF portfolio margin calculator and
//! regulatory IM Schedule calculator (`OREAnalytics` `orea/simm`).
//!
//! All numerical outputs are generic over `T: Real` so sensitivities pass cleanly
//! through forward (`Dual`, `Dual2`) and reverse (`TapeVar`) automatic differentiation,
//! including zero-sensitivity and concentration-threshold regimes.

use crate::sa_cva::net_sensitivities;
use ql_ad::Real;
use ql_math::sample_moments::OrderedRiskSum;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// Standard normal 99.5% quantile $\Phi^{-1}(0.995)$ used by ISDA SIMM Curvature $\lambda(\theta)$.
const Q_995: f64 = 2.575_829_303_548_900_4;
/// ISDA SIMM 10-day implied-vol scaling factor $\sqrt{365 / 14} / \Phi^{-1}(0.99)$.
const SIGMA_MULTIPLIER_10D: f64 = 2.194_864_712_328_150_7;

/// Errors returned by CRIF SIMM and IM Schedule evaluation routines.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum CrifSimmError {
    #[error("non-finite value in {0}")]
    NonFiniteInput(String),
    #[error("missing FX conversion rate to calculation currency for '{0}'")]
    MissingFxRate(String),
    #[error("invalid FX conversion rate for '{ccy}': must be finite and strictly positive")]
    InvalidFxRate { ccy: String },
    #[error("invalid CRIF record: {0}")]
    InvalidRecord(String),
    #[error("invalid IM schedule trade: {0}")]
    InvalidScheduleTrade(String),
    #[error("unknown bucket '{bucket}' for risk type {risk_type:?}")]
    UnknownBucket {
        risk_type: CrifRiskType,
        bucket: String,
    },
    #[error("unknown tenor label '{label}' for risk type {risk_type:?}")]
    UnknownLabel {
        risk_type: CrifRiskType,
        label: String,
    },
}

/// ISDA CRIF risk types supported by the SIMM and IM Schedule engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CrifRiskType {
    IRCurve,
    XCcyBasis,
    Inflation,
    IRVol,
    InflationVol,
    CreditQ,
    CreditVol,
    CreditNonQ,
    CreditVolNonQ,
    Equity,
    EquityVol,
    Commodity,
    CommodityVol,
    FX,
    FXVol,
    BaseCorr,
    ProductClassMultiplier,
    AddOnNotionalFactor,
    Notional,
    AddOnFixedAmount,
    PV,
}

impl CrifRiskType {
    /// Returns `true` when the record stores a dimensionless factor rather than a currency amount.
    #[inline]
    pub fn is_dimensionless_factor(self) -> bool {
        matches!(
            self,
            Self::ProductClassMultiplier | Self::AddOnNotionalFactor
        )
    }

    pub(crate) fn has_currency_qualifier(self) -> bool {
        matches!(
            self,
            Self::IRCurve
                | Self::XCcyBasis
                | Self::Inflation
                | Self::IRVol
                | Self::InflationVol
                | Self::FX
        )
    }

    // Same-name tenors in these buckets have correlation one.
    fn nets_vega_tenors(self) -> bool {
        matches!(self, Self::EquityVol | Self::CommodityVol | Self::FXVol)
    }
}

/// ISDA SIMM product class silo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimmProductClass {
    RatesFx,
    Credit,
    Equity,
    Commodity,
}

impl SimmProductClass {
    pub const ALL: [Self; 4] = [Self::RatesFx, Self::Credit, Self::Equity, Self::Commodity];

    /// Parses standard CRIF product-class labels (`"RatesFX"`, `"Credit"`, `"Equity"`, `"Commodity"`).
    pub fn from_label(label: &str) -> Option<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "ratesfx" | "rates_fx" | "rates" | "fx" => Some(Self::RatesFx),
            "credit" => Some(Self::Credit),
            "equity" => Some(Self::Equity),
            "commodity" => Some(Self::Commodity),
            _ => None,
        }
    }
}

/// Historical 10-day ISDA SIMM calibrations. Callers select the edition
/// applicable to their valuation date and agreement. This enum does not
/// include 2.9+2606, effective 5 December 2026.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimmVersion {
    /// ISDA SIMM v2.6 (10-day MPOR).
    V2_6,
    /// ISDA SIMM v2.7 (2412 calibration, 10-day MPOR).
    V2_7,
    /// ISDA SIMM v2.8 (2512 calibration, 10-day MPOR).
    V2_8,
}

/// Initial-margin posting perspective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimmSide {
    /// Collect / Call initial margin from counterparty (sensitivity sign `+1`).
    Call,
    /// Post initial margin to counterparty (sensitivity sign `-1`).
    Post,
}

/// Single CRIF sensitivity or parameter row.
#[derive(Clone, Debug, PartialEq)]
pub struct CrifRecord<T: Real = f64> {
    pub trade_id: String,
    pub product_class: SimmProductClass,
    pub risk_type: CrifRiskType,
    pub qualifier: String,
    pub bucket: String,
    pub label1: String,
    pub label2: String,
    pub amount_ccy: String,
    pub amount: T,
}

impl<T: Real> CrifRecord<T> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        trade_id: impl Into<String>,
        product_class: SimmProductClass,
        risk_type: CrifRiskType,
        qualifier: impl Into<String>,
        bucket: impl Into<String>,
        label1: impl Into<String>,
        label2: impl Into<String>,
        amount_ccy: impl Into<String>,
        amount: T,
    ) -> Self {
        Self {
            trade_id: trade_id.into(),
            product_class,
            risk_type,
            qualifier: qualifier.into(),
            bucket: bucket.into(),
            label1: label1.into(),
            label2: label2.into(),
            amount_ccy: amount_ccy.into(),
            amount,
        }
    }
}

/// Per-risk-class SIMM margin components inside one product class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrifSimmRiskClassBreakdown<T: Real = f64> {
    pub delta: T,
    pub vega: T,
    pub curvature: T,
    pub base_corr: T,
    pub total: T,
}

impl<T: Real> CrifSimmRiskClassBreakdown<T> {
    fn from_components(delta: T, vega: T, curvature: T, base_corr: T) -> Self {
        Self {
            delta,
            vega,
            curvature,
            base_corr,
            total: delta + vega + curvature + base_corr,
        }
    }
}

/// Aggregated SIMM margin breakdown for one [`SimmProductClass`].
#[derive(Clone, Debug, PartialEq)]
pub struct CrifSimmProductClassReport<T: Real = f64> {
    pub product_class: SimmProductClass,
    pub interest_rate: CrifSimmRiskClassBreakdown<T>,
    pub credit_qualifying: CrifSimmRiskClassBreakdown<T>,
    pub credit_non_qualifying: CrifSimmRiskClassBreakdown<T>,
    pub equity: CrifSimmRiskClassBreakdown<T>,
    pub commodity: CrifSimmRiskClassBreakdown<T>,
    pub fx: CrifSimmRiskClassBreakdown<T>,
    pub base_margin: T,
    /// For a multi-set breakdown this is the base-margin-weighted multiplier,
    /// or one when the combined base margin vanishes.
    pub multiplier: T,
    pub scaled_margin: T,
}

/// Complete SIMM result for one margin side (`Call` or `Post`).
#[derive(Clone, Debug, PartialEq)]
pub struct CrifSimmSideReport<T: Real = f64> {
    pub side: SimmSide,
    pub product_classes: BTreeMap<SimmProductClass, CrifSimmProductClassReport<T>>,
    pub simm_base_total: T,
    pub product_class_multiplier_addon: T,
    pub notional_factor_addon: T,
    pub fixed_addon: T,
    pub total_im: T,
}

impl<T: Real> CrifSimmSideReport<T> {
    /// MGN20.14–15 permits offsets only inside one legal netting set.
    pub(crate) fn aggregate_sets(sets: &[Self], side: SimmSide) -> Result<Self, CrifSimmError> {
        fn sum<T: Real>(terms: impl Iterator<Item = T>) -> Result<T, CrifSimmError> {
            let mut total = OrderedRiskSum::default();
            for x in terms {
                total.add(x);
            }
            let value = total.uncompensated_value();
            if !value.all_lanes_finite() {
                return Err(CrifSimmError::NonFiniteInput("SIMM netting-set sum".into()));
            }
            Ok(value)
        }

        fn class<'a, T: Real + 'a>(
            amounts: impl Iterator<Item = &'a CrifSimmRiskClassBreakdown<T>> + Clone,
        ) -> Result<CrifSimmRiskClassBreakdown<T>, CrifSimmError> {
            Ok(CrifSimmRiskClassBreakdown {
                delta: sum(amounts.clone().map(|r| r.delta))?,
                vega: sum(amounts.clone().map(|r| r.vega))?,
                curvature: sum(amounts.clone().map(|r| r.curvature))?,
                base_corr: sum(amounts.clone().map(|r| r.base_corr))?,
                total: sum(amounts.map(|r| r.total))?,
            })
        }

        let mut product_classes = BTreeMap::new();
        for pc in SimmProductClass::ALL {
            let rows: Vec<_> = sets
                .iter()
                .filter_map(|s| s.product_classes.get(&pc))
                .collect();
            let Some(&first) = rows.first() else { continue };
            if rows.len() == 1 {
                product_classes.insert(pc, first.clone());
                continue;
            }
            let base_margin = sum(rows.iter().map(|r| r.base_margin))?;
            let scaled_margin = sum(rows.iter().map(|r| r.scaled_margin))?;
            let multiplier = if base_margin.val() == 0. {
                T::one()
            } else {
                scaled_margin / base_margin
            };
            if !multiplier.all_lanes_finite() {
                return Err(CrifSimmError::NonFiniteInput(
                    "SIMM netting-set multiplier".into(),
                ));
            }
            product_classes.insert(
                pc,
                CrifSimmProductClassReport {
                    product_class: pc,
                    interest_rate: class(rows.iter().map(|r| &r.interest_rate))?,
                    credit_qualifying: class(rows.iter().map(|r| &r.credit_qualifying))?,
                    credit_non_qualifying: class(rows.iter().map(|r| &r.credit_non_qualifying))?,
                    equity: class(rows.iter().map(|r| &r.equity))?,
                    commodity: class(rows.iter().map(|r| &r.commodity))?,
                    fx: class(rows.iter().map(|r| &r.fx))?,
                    base_margin,
                    scaled_margin,
                    multiplier,
                },
            );
        }
        Ok(Self {
            side,
            product_classes,
            simm_base_total: sum(sets.iter().map(|r| r.simm_base_total))?,
            product_class_multiplier_addon: sum(sets
                .iter()
                .map(|r| r.product_class_multiplier_addon))?,
            notional_factor_addon: sum(sets.iter().map(|r| r.notional_factor_addon))?,
            fixed_addon: sum(sets.iter().map(|r| r.fixed_addon))?,
            total_im: sum(sets.iter().map(|r| r.total_im))?,
        })
    }
}

/// Portfolio-level CRIF SIMM report covering both `Call` (Collect) and `Post` sides.
#[derive(Clone, Debug, PartialEq)]
pub struct CrifSimmPortfolioReport<T: Real = f64> {
    pub version: SimmVersion,
    pub calc_ccy: String,
    pub call: CrifSimmSideReport<T>,
    pub post: CrifSimmSideReport<T>,
    /// Convenience alias equal to `call.total_im` (Collect / Call side initial margin).
    pub total_im: T,
}

// ---------------------------------------------------------------------------
// ISDA SIMM v2.6 / v2.7 / v2.8 Official Calibration Tables (from ORE)
// ---------------------------------------------------------------------------

#[rustfmt::skip]
const IR_TENOR_DAYS: [f64; 12] = [
    14.0, 365.0 / 12.0, 3.0 * 365.0 / 12.0, 6.0 * 365.0 / 12.0,
    365.0, 2.0 * 365.0, 3.0 * 365.0, 5.0 * 365.0, 10.0 * 365.0, 15.0 * 365.0, 20.0 * 365.0, 30.0 * 365.0,
];

const CREDIT_TENOR_DAYS: [f64; 5] = [365.0, 2.0 * 365.0, 3.0 * 365.0, 5.0 * 365.0, 10.0 * 365.0];

/// ISDA SIMM version calibration parameters (weights, USD-million concentration thresholds, correlations).
struct SimmParams {
    psi: [[f64; 6]; 6],
    ir_rw: [[f64; 12]; 3],
    inflation_rw: f64,
    xccy_basis_rw: f64,
    ir_vol_rw: f64,
    credit_vol_rw: f64,
    commodity_vol_rw: f64,
    fx_vol_rw: f64,
    base_corr_rw: f64,
    credit_q_rw: [f64; 13],
    credit_non_q_rw: [f64; 3],
    equity_rw: [f64; 13],
    equity_vol_rw: [f64; 13],
    commodity_rw: [f64; 17],
    fx_rw: [[f64; 2]; 2],
    fx_high_vol_ccys: &'static [&'static str],
    hvr_ir: f64,
    hvr_equity: f64,
    hvr_commodity: f64,
    hvr_fx: f64,
    conc_ir: [f64; 4],
    conc_ir_vol: [f64; 4],
    conc_credit_q: [f64; 13],
    conc_credit_non_q: [f64; 3],
    conc_credit_vol: f64,
    conc_credit_vol_non_q: f64,
    conc_equity: [f64; 13],
    conc_equity_vol: [f64; 13],
    conc_commodity: [f64; 17],
    conc_commodity_vol: [f64; 17],
    conc_fx: [f64; 3],
    conc_fx_vol: [f64; 6],
    ir_tenor_corr: [f64; 66],
    ir_sub_curve_corr: f64,
    ir_inter_ccy_corr: f64,
    inf_corr: f64,
    inf_vol_corr: f64,
    xccy_corr: f64,
    crq_same_intra: f64,
    crq_diff_intra: f64,
    crq_res_intra: f64,
    crq_inter: [f64; 66],
    crnq_same_intra: f64,
    crnq_diff_intra: f64,
    crnq_res_intra: f64,
    crnq_inter: f64,
    eq_intra: [f64; 12],
    eq_inter: [f64; 66],
    com_intra: [f64; 17],
    com_inter: [f64; 136],
    fx_reg_corr: [[f64; 2]; 2],
    fx_high_corr: [[f64; 2]; 2],
    fx_vol_corr: f64,
    base_corr_corr: f64,
}

#[rustfmt::skip]
const SIMM_V2_6: SimmParams = SimmParams {
    psi: [
        [1.00, 0.04, 0.04, 0.07, 0.37, 0.14], [0.04, 1.00, 0.54, 0.70, 0.27, 0.37],
        [0.04, 0.54, 1.00, 0.46, 0.24, 0.15], [0.07, 0.70, 0.46, 1.00, 0.35, 0.39],
        [0.37, 0.27, 0.24, 0.35, 1.00, 0.35], [0.14, 0.37, 0.15, 0.39, 0.35, 1.00],
    ],
    ir_rw: [
        [109., 105., 90., 71., 66., 66., 64., 60., 60., 61., 61., 67.],
        [15., 18., 9.0, 11., 13., 15., 19., 23., 23., 22., 22., 23.],
        [163., 109., 87., 89., 102., 96., 101., 97., 97., 102., 106., 101.],
    ],
    inflation_rw: 61.0, xccy_basis_rw: 21.0, ir_vol_rw: 0.23, credit_vol_rw: 0.76, commodity_vol_rw: 0.55,
    fx_vol_rw: 0.48, base_corr_rw: 10.0,
    credit_q_rw: [75., 90., 84., 54., 62., 48., 185., 343., 255., 250., 214., 173., 343.],
    credit_non_q_rw: [280., 1300., 1300.],
    equity_rw: [30., 33., 36., 29., 26., 25., 34., 28., 36., 50., 19., 19., 50.],
    equity_vol_rw: [0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.96, 0.45],
    commodity_rw: [48., 29., 33., 25., 35., 30., 60., 52., 68., 63., 21., 21., 15., 16., 13., 68., 17.],
    fx_rw: [[7.4, 14.7], [14.7, 21.4]], fx_high_vol_ccys: &["BRL", "RUB", "TRY"],
    hvr_ir: 0.47, hvr_equity: 0.60, hvr_commodity: 0.74, hvr_fx: 0.57, conc_ir: [30., 330., 130., 61.],
    conc_ir_vol: [74., 4900., 520., 970.],
    conc_credit_q: [1., 0.17, 0.17, 0.17, 0.17, 0.17, 1., 0.17, 0.17, 0.17, 0.17, 0.17, 0.17],
    conc_credit_non_q: [9.5, 0.5, 0.5], conc_credit_vol: 360., conc_credit_vol_non_q: 70.,
    conc_equity: [3., 3., 3., 3., 12., 12., 12., 12., 0.64, 0.37, 810., 810., 0.37],
    conc_equity_vol: [210., 210., 210., 210., 1300., 1300., 1300., 1300., 39., 190., 6400., 6400., 39.],
    conc_commodity: [310., 2100., 1700., 1700., 1700., 2800., 2800., 2700., 2700., 52., 530., 1300., 100., 100., 100., 52., 4000.],
    conc_commodity_vol: [390., 2900., 310., 310., 310., 6300., 6300., 1200., 1200., 120., 390., 1300., 590., 590., 590., 69., 69.],
    conc_fx: [3300., 880., 170.], conc_fx_vol: [2800., 1400., 590., 520., 340., 210.],
    ir_tenor_corr: [
        0.77, 0.67, 0.59, 0.48, 0.39, 0.34, 0.30, 0.25, 0.23, 0.21, 0.20, 0.84, 0.74, 0.56, 0.43, 0.36,
        0.31, 0.26, 0.21, 0.19, 0.19, 0.88, 0.69, 0.55, 0.47, 0.40, 0.34, 0.27, 0.25, 0.25, 0.86, 0.73,
        0.65, 0.57, 0.49, 0.40, 0.38, 0.37, 0.94, 0.87, 0.79, 0.68, 0.60, 0.57, 0.55, 0.96, 0.91, 0.80,
        0.74, 0.70, 0.69, 0.97, 0.88, 0.81, 0.77, 0.76, 0.95, 0.90, 0.86, 0.85, 0.97, 0.94, 0.94, 0.98,
        0.97, 0.99,
    ],
    ir_sub_curve_corr: 0.993, ir_inter_ccy_corr: 0.32, inf_corr: 0.24, inf_vol_corr: 0.24, xccy_corr: 0.04,
    crq_same_intra: 0.93, crq_diff_intra: 0.46, crq_res_intra: 0.50,
    crq_inter: [
        0.38, 0.38, 0.35, 0.37, 0.34, 0.42, 0.32, 0.34, 0.33, 0.34, 0.33, 0.48, 0.46, 0.48, 0.46, 0.39,
        0.40, 0.41, 0.41, 0.43, 0.40, 0.50, 0.51, 0.50, 0.40, 0.39, 0.45, 0.44, 0.47, 0.42, 0.50, 0.50,
        0.37, 0.37, 0.41, 0.43, 0.45, 0.40, 0.50, 0.39, 0.38, 0.43, 0.43, 0.46, 0.42, 0.37, 0.35, 0.39,
        0.41, 0.44, 0.41, 0.33, 0.37, 0.37, 0.35, 0.35, 0.36, 0.37, 0.37, 0.36, 0.41, 0.40, 0.38, 0.41,
        0.39, 0.40,
    ],
    crnq_same_intra: 0.83, crnq_diff_intra: 0.32, crnq_res_intra: 0.50, crnq_inter: 0.43,
    eq_intra: [0.18, 0.20, 0.28, 0.24, 0.25, 0.36, 0.35, 0.37, 0.23, 0.27, 0.45, 0.45],
    eq_inter: [
        0.18, 0.19, 0.19, 0.14, 0.16, 0.15, 0.16, 0.18, 0.12, 0.19, 0.19, 0.22, 0.21, 0.15, 0.18, 0.17,
        0.19, 0.20, 0.14, 0.21, 0.21, 0.22, 0.13, 0.16, 0.18, 0.17, 0.22, 0.13, 0.20, 0.20, 0.17, 0.22,
        0.22, 0.23, 0.22, 0.17, 0.26, 0.26, 0.29, 0.26, 0.29, 0.14, 0.24, 0.32, 0.32, 0.34, 0.36, 0.17,
        0.30, 0.39, 0.39, 0.33, 0.16, 0.28, 0.36, 0.36, 0.17, 0.29, 0.40, 0.40, 0.13, 0.21, 0.21, 0.30,
        0.30, 0.45,
    ],
    com_intra: [0.83, 0.97, 0.93, 0.97, 0.98, 0.90, 0.98, 0.49, 0.80, 0.46, 0.58, 0.53, 0.62, 0.16, 0.18, 0.00, 0.38],
    com_inter: [
        0.22, 0.18, 0.21, 0.20, 0.24, 0.49, 0.16, 0.38, 0.14, 0.10, 0.02, 0.12, 0.11, 0.02, 0.00, 0.17, 0.92,
        0.90, 0.88, 0.25, 0.08, 0.19, 0.17, 0.17, 0.42, 0.28, 0.36, 0.27, 0.20, 0.00, 0.64, 0.87, 0.84, 0.16,
        0.07, 0.15, 0.10, 0.18, 0.33, 0.22, 0.27, 0.23, 0.16, 0.00, 0.54, 0.77, 0.19, 0.11, 0.18, 0.16, 0.14,
        0.32, 0.22, 0.28, 0.22, 0.11, 0.00, 0.58, 0.19, 0.09, 0.12, 0.13, 0.18, 0.42, 0.34, 0.32, 0.29, 0.13,
        0.00, 0.59, 0.31, 0.62, 0.23, 0.10, 0.21, 0.05, 0.18, 0.10, 0.08, 0.00, 0.28, 0.21, 0.79, 0.17, 0.10,
        -0.08, 0.10, 0.07, -0.02, 0.00, 0.13, 0.16, 0.08, 0.13, -0.07, 0.07, 0.05, 0.02, 0.00, 0.19, 0.15, 0.09,
        -0.06, 0.06, 0.06, 0.01, 0.00, 0.16, 0.16, 0.09, 0.14, 0.09, 0.03, 0.00, 0.11, 0.36, 0.30, 0.25, 0.18,
        0.00, 0.37, 0.20, 0.18, 0.11, 0.00, 0.26, 0.28, 0.19, 0.00, 0.39, 0.13, 0.00, 0.26, 0.00, 0.21, 0.00,
    ],
    fx_reg_corr: [[0.50, 0.25], [0.25, -0.05]], fx_high_corr: [[0.88, 0.72], [0.72, 0.50]],
    fx_vol_corr: 0.50, base_corr_corr: 0.29,
};

#[rustfmt::skip]
const SIMM_V2_7: SimmParams = SimmParams {
    psi: [
        [1.00, 0.11, 0.14, 0.10, 0.30, 0.10], [0.11, 1.00, 0.63, 0.66, 0.18, 0.25],
        [0.14, 0.63, 1.00, 0.52, 0.21, 0.17], [0.10, 0.66, 0.52, 1.00, 0.28, 0.32],
        [0.30, 0.18, 0.21, 0.28, 1.00, 0.25], [0.10, 0.25, 0.17, 0.32, 0.25, 1.00],
    ],
    ir_rw: [
        [108., 106., 91., 68., 68., 69., 66., 61., 60., 57., 57., 65.],
        [15., 18., 11., 10., 11., 15., 18., 23., 25., 23., 23., 25.],
        [172., 105., 84., 89., 105., 97., 103., 93., 88., 98., 101., 96.],
    ],
    inflation_rw: 52.0, xccy_basis_rw: 22.0, ir_vol_rw: 0.21, credit_vol_rw: 0.34, commodity_vol_rw: 0.37,
    fx_vol_rw: 0.35, base_corr_rw: 9.6,
    credit_q_rw: [63., 84., 74., 53., 55., 40., 165., 235., 187., 202., 148., 152., 235.],
    credit_non_q_rw: [210., 2700., 2700.],
    equity_rw: [28., 29., 29., 28., 23., 24., 25., 29., 33., 41., 16., 16., 41.],
    equity_vol_rw: [0.26, 0.26, 0.26, 0.26, 0.26, 0.26, 0.26, 0.26, 0.26, 0.26, 0.26, 0.60, 0.26],
    commodity_rw: [48., 21., 23., 20., 24., 33., 61., 37., 64., 45., 21., 17., 16., 17., 10., 64., 16.],
    fx_rw: [[7.0, 21.4], [21.4, 35.9]], fx_high_vol_ccys: &["ARS", "RUB", "TRY"],
    hvr_ir: 0.75, hvr_equity: 0.58, hvr_commodity: 0.90, hvr_fx: 0.66, conc_ir: [51., 210., 100., 230.],
    conc_ir_vol: [110., 4400., 480., 860.],
    conc_credit_q: [1., 0.19, 0.19, 0.19, 0.19, 0.19, 1., 0.19, 0.19, 0.19, 0.19, 0.19, 0.19],
    conc_credit_non_q: [4.2, 0.19, 0.19], conc_credit_vol: 270., conc_credit_vol_non_q: 22.,
    conc_equity: [2.8, 2.8, 2.8, 2.8, 14., 14., 14., 14., 0.70, 0.33, 730., 730., 0.33],
    conc_equity_vol: [270., 270., 270., 270., 780., 780., 780., 780., 84., 290., 3200., 3200., 84.],
    conc_commodity: [310., 2500., 1700., 1700., 1700., 2300., 2300., 1800., 1800., 52., 530., 1600., 100., 100., 100., 52., 4000.],
    conc_commodity_vol: [480., 2400., 250., 250., 250., 7000., 7000., 1300., 1300., 100., 520., 740., 790., 790., 790., 62., 62.],
    conc_fx: [3100., 950., 160.], conc_fx_vol: [2800., 1400., 740., 670., 440., 270.],
    ir_tenor_corr: [
        0.74, 0.64, 0.52, 0.39, 0.28, 0.24, 0.21, 0.17, 0.17, 0.16, 0.16, 0.84, 0.70, 0.49, 0.35, 0.29,
        0.24, 0.20, 0.15, 0.14, 0.14, 0.89, 0.68, 0.52, 0.45, 0.38, 0.33, 0.27, 0.24, 0.25, 0.86, 0.73,
        0.65, 0.58, 0.51, 0.46, 0.42, 0.42, 0.94, 0.88, 0.81, 0.73, 0.68, 0.63, 0.62, 0.97, 0.92, 0.85,
        0.81, 0.76, 0.75, 0.97, 0.91, 0.87, 0.81, 0.81, 0.96, 0.93, 0.88, 0.88, 0.98, 0.95, 0.95, 0.98,
        0.97, 0.98,
    ],
    ir_sub_curve_corr: 0.983, ir_inter_ccy_corr: 0.34, inf_corr: 0.37, inf_vol_corr: 0.37, xccy_corr: -0.05,
    crq_same_intra: 0.94, crq_diff_intra: 0.47, crq_res_intra: 0.50,
    crq_inter: [
        0.41, 0.39, 0.36, 0.38, 0.36, 0.43, 0.31, 0.36, 0.36, 0.35, 0.37, 0.48, 0.46, 0.47, 0.46, 0.41,
        0.37, 0.44, 0.43, 0.43, 0.41, 0.51, 0.51, 0.52, 0.42, 0.35, 0.47, 0.46, 0.46, 0.44, 0.50, 0.51,
        0.40, 0.33, 0.44, 0.45, 0.44, 0.44, 0.52, 0.40, 0.33, 0.44, 0.44, 0.45, 0.45, 0.41, 0.33, 0.44,
        0.44, 0.45, 0.47, 0.31, 0.40, 0.39, 0.38, 0.41, 0.33, 0.33, 0.31, 0.33, 0.42, 0.41, 0.41, 0.41,
        0.42, 0.40,
    ],
    crnq_same_intra: 0.85, crnq_diff_intra: 0.29, crnq_res_intra: 0.50, crnq_inter: 0.61,
    eq_intra: [0.14, 0.16, 0.26, 0.21, 0.22, 0.31, 0.34, 0.35, 0.25, 0.21, 0.43, 0.43],
    eq_inter: [
        0.15, 0.17, 0.16, 0.13, 0.14, 0.14, 0.14, 0.16, 0.11, 0.17, 0.17, 0.19, 0.18, 0.14, 0.17, 0.17,
        0.17, 0.19, 0.13, 0.19, 0.19, 0.20, 0.14, 0.17, 0.21, 0.17, 0.21, 0.13, 0.20, 0.20, 0.17, 0.21,
        0.21, 0.22, 0.20, 0.16, 0.24, 0.24, 0.25, 0.23, 0.26, 0.13, 0.19, 0.29, 0.29, 0.30, 0.33, 0.17,
        0.24, 0.34, 0.34, 0.30, 0.18, 0.23, 0.33, 0.33, 0.17, 0.24, 0.37, 0.37, 0.13, 0.20, 0.20, 0.24,
        0.24, 0.43,
    ],
    com_intra: [0.83, 0.98, 0.98, 0.98, 0.98, 0.94, 0.94, 0.37, 0.58, 0.50, 0.61, 0.62, 0.57, 0.14, 0.16, 0.00, 0.34],
    com_inter: [
        0.22, 0.17, 0.26, 0.23, 0.30, 0.63, 0.20, 0.42, 0.20, 0.13, 0.10, 0.13, 0.10, 0.02, 0.00, 0.19, 0.94,
        0.91, 0.88, 0.25, 0.08, 0.19, 0.10, 0.17, 0.40, 0.29, 0.30, 0.24, 0.17, 0.00, 0.63, 0.90, 0.86, 0.19,
        0.03, 0.15, 0.06, 0.20, 0.37, 0.26, 0.29, 0.22, 0.16, 0.00, 0.58, 0.80, 0.28, 0.10, 0.23, 0.13, 0.21,
        0.35, 0.19, 0.32, 0.19, 0.15, 0.00, 0.58, 0.18, 0.12, 0.16, 0.08, 0.21, 0.40, 0.31, 0.28, 0.29, 0.18,
        0.00, 0.59, 0.24, 0.60, 0.16, 0.00, 0.17, 0.07, 0.19, 0.03, 0.13, 0.00, 0.29, 0.14, 0.70, 0.07, 0.09,
        0.08, 0.12, 0.05, 0.01, 0.00, 0.16, 0.14, 0.00, 0.10, 0.03, 0.13, 0.03, 0.06, 0.00, 0.19, 0.03, 0.06,
        -0.02, 0.14, 0.04, 0.01, 0.00, 0.15, 0.16, 0.10, 0.08, 0.10, 0.01, 0.00, 0.08, 0.41, 0.28, 0.22, 0.18,
        0.00, 0.37, 0.20, 0.19, 0.10, 0.00, 0.25, 0.17, 0.16, 0.00, 0.32, 0.13, 0.00, 0.22, 0.00, 0.18, 0.00,
    ],
    fx_reg_corr: [[0.50, 0.16], [0.16, -0.41]], fx_high_corr: [[0.95, 0.84], [0.84, 0.50]],
    fx_vol_corr: 0.50, base_corr_corr: 0.21,
};

#[rustfmt::skip]
const SIMM_V2_8: SimmParams = SimmParams {
    psi: [
        [1.00, 0.09, 0.07, 0.11, 0.34, 0.15], [0.09, 1.00, 0.62, 0.61, 0.35, 0.25],
        [0.07, 0.62, 1.00, 0.47, 0.28, 0.14], [0.11, 0.61, 0.47, 1.00, 0.41, 0.25],
        [0.34, 0.35, 0.28, 0.41, 1.00, 0.28], [0.15, 0.25, 0.14, 0.25, 0.28, 1.00],
    ],
    ir_rw: [
        [107., 101., 90., 69., 68., 69., 66., 61., 60., 58., 58., 66.],
        [15., 18., 12., 11., 15., 21., 23., 25., 29., 27., 26., 28.],
        [167., 102., 79., 82., 90., 93., 92., 88., 88., 98., 101., 96.],
    ],
    inflation_rw: 51.0, xccy_basis_rw: 21.0, ir_vol_rw: 0.20, credit_vol_rw: 0.42, commodity_vol_rw: 0.34,
    fx_vol_rw: 0.33, base_corr_rw: 9.7,
    credit_q_rw: [68., 75., 75., 49., 53., 44., 165., 271., 136., 227., 423., 200., 423.],
    credit_non_q_rw: [210., 2700., 2700.],
    equity_rw: [29., 31., 31., 29., 23., 24., 27., 29., 34., 38., 15., 15., 38.],
    equity_vol_rw: [0.29, 0.29, 0.29, 0.29, 0.29, 0.29, 0.29, 0.29, 0.29, 0.29, 0.29, 0.72, 0.29],
    commodity_rw: [22., 21., 23., 18., 24., 22., 27., 36., 29., 44., 20., 19., 14., 17., 11., 44., 16.],
    fx_rw: [[7.4, 31.7], [31.7, 31.7]],
    fx_high_vol_ccys: &["ARS", "EGP", "ETB", "GHS", "ISK", "LBP", "NGN", "SCR", "ZMW"],
    hvr_ir: 0.74, hvr_equity: 0.56, hvr_commodity: 0.81, hvr_fx: 0.67, conc_ir: [71., 220., 110., 370.],
    conc_ir_vol: [160., 3800., 520., 1100.],
    conc_credit_q: [1., 0.19, 0.19, 0.19, 0.19, 0.19, 1., 0.19, 0.19, 0.19, 0.19, 0.19, 0.19],
    conc_credit_non_q: [0.19, 0.19, 0.19], conc_credit_vol: 300., conc_credit_vol_non_q: 2.1,
    conc_equity: [4., 4., 4., 4., 20., 20., 20., 20., 0.98, 0.40, 650., 650., 0.40],
    conc_equity_vol: [370., 370., 370., 370., 1100., 1100., 1100., 1100., 100., 260., 3800., 3800., 100.],
    conc_commodity: [310., 2500., 1700., 1700., 1700., 2300., 2300., 1600., 1600., 52., 570., 1600., 100., 100., 100., 52., 4000.],
    conc_commodity_vol: [200., 2200., 230., 230., 230., 3300., 3300., 730., 730., 89., 450., 770., 630., 630., 630., 56., 56.],
    conc_fx: [2100., 710., 120.], conc_fx_vol: [2900., 1500., 840., 760., 490., 310.],
    ir_tenor_corr: [
        0.74, 0.65, 0.54, 0.40, 0.29, 0.25, 0.22, 0.17, 0.16, 0.14, 0.14, 0.85, 0.72, 0.50, 0.36, 0.30,
        0.25, 0.20, 0.16, 0.14, 0.14, 0.90, 0.69, 0.53, 0.46, 0.40, 0.34, 0.27, 0.25, 0.25, 0.86, 0.73,
        0.65, 0.58, 0.52, 0.47, 0.44, 0.42, 0.94, 0.87, 0.81, 0.73, 0.69, 0.64, 0.63, 0.97, 0.92, 0.86,
        0.82, 0.77, 0.76, 0.97, 0.91, 0.87, 0.82, 0.81, 0.96, 0.93, 0.89, 0.88, 0.98, 0.95, 0.95, 0.98,
        0.97, 0.98,
    ],
    ir_sub_curve_corr: 0.981, ir_inter_ccy_corr: 0.35, inf_corr: 0.42, inf_vol_corr: 0.42, xccy_corr: -0.01,
    crq_same_intra: 0.92, crq_diff_intra: 0.46, crq_res_intra: 0.50,
    crq_inter: [
        0.38, 0.38, 0.36, 0.36, 0.36, 0.41, 0.28, 0.34, 0.35, 0.35, 0.35, 0.45, 0.43, 0.42, 0.43, 0.42,
        0.31, 0.39, 0.39, 0.38, 0.37, 0.48, 0.47, 0.49, 0.43, 0.30, 0.42, 0.42, 0.41, 0.40, 0.46, 0.50,
        0.42, 0.29, 0.39, 0.41, 0.39, 0.40, 0.47, 0.40, 0.28, 0.38, 0.39, 0.39, 0.38, 0.42, 0.28, 0.39,
        0.41, 0.39, 0.42, 0.29, 0.37, 0.39, 0.36, 0.36, 0.28, 0.28, 0.27, 0.29, 0.36, 0.36, 0.35, 0.36,
        0.39, 0.35,
    ],
    crnq_same_intra: 0.86, crnq_diff_intra: 0.50, crnq_res_intra: 0.50, crnq_inter: 0.79,
    eq_intra: [0.14, 0.17, 0.24, 0.19, 0.18, 0.27, 0.30, 0.30, 0.22, 0.20, 0.39, 0.39],
    eq_inter: [
        0.15, 0.17, 0.15, 0.11, 0.13, 0.13, 0.13, 0.16, 0.09, 0.15, 0.15, 0.19, 0.17, 0.11, 0.14, 0.15,
        0.14, 0.18, 0.10, 0.16, 0.16, 0.19, 0.12, 0.16, 0.20, 0.16, 0.20, 0.12, 0.18, 0.18, 0.14, 0.18,
        0.19, 0.19, 0.18, 0.14, 0.22, 0.22, 0.21, 0.20, 0.22, 0.10, 0.16, 0.24, 0.24, 0.26, 0.28, 0.14,
        0.20, 0.30, 0.30, 0.27, 0.15, 0.20, 0.30, 0.30, 0.13, 0.20, 0.32, 0.32, 0.10, 0.15, 0.15, 0.20,
        0.20, 0.39,
    ],
    com_intra: [0.72, 0.97, 0.98, 0.98, 0.98, 0.92, 0.92, 0.37, 0.65, 0.47, 0.61, 0.66, 0.61, 0.18, 0.17, 0.00, 0.31],
    com_inter: [
        0.25, 0.20, 0.28, 0.27, 0.22, 0.56, 0.14, 0.36, 0.18, 0.14, 0.14, 0.24, 0.11, 0.04, 0.00, 0.23, 0.94,
        0.92, 0.90, 0.21, 0.26, 0.12, 0.19, 0.17, 0.41, 0.27, 0.30, 0.25, 0.16, 0.00, 0.60, 0.91, 0.88, 0.19,
        0.26, 0.10, 0.13, 0.20, 0.41, 0.25, 0.30, 0.26, 0.12, 0.00, 0.59, 0.84, 0.28, 0.29, 0.18, 0.18, 0.19,
        0.40, 0.23, 0.33, 0.22, 0.11, 0.00, 0.60, 0.14, 0.30, 0.09, 0.19, 0.22, 0.40, 0.27, 0.30, 0.29, 0.15,
        0.00, 0.56, 0.29, 0.55, 0.12, 0.08, 0.21, 0.10, 0.17, 0.02, 0.07, 0.00, 0.27, 0.14, 0.55, 0.08, 0.14,
        0.17, 0.29, 0.11, 0.07, 0.00, 0.29, 0.16, 0.01, 0.12, 0.07, 0.10, 0.03, 0.01, 0.00, 0.18, 0.01, 0.14,
        0.10, 0.21, 0.06, 0.06, 0.00, 0.17, 0.15, 0.13, 0.09, 0.09, 0.00, 0.00, 0.13, 0.37, 0.27, 0.21, 0.16,
        0.00, 0.40, 0.20, 0.18, 0.11, 0.00, 0.24, 0.16, 0.10, 0.00, 0.31, 0.14, 0.00, 0.20, 0.00, 0.17, 0.00,
    ],
    fx_reg_corr: [[0.50, 0.12], [0.12, 0.03]], fx_high_corr: [[0.97, 0.70], [0.70, 0.50]],
    fx_vol_corr: 0.50, base_corr_corr: 0.10,
};

// ISDA SIMM v2.6, section K, paragraph 88. Shared with the supplied-weight proxies.
pub(crate) const SIMM_V26_PSI: [[f64; 6]; 6] = SIMM_V2_6.psi;

#[inline]
fn params_for(version: SimmVersion) -> &'static SimmParams {
    match version {
        SimmVersion::V2_6 => &SIMM_V2_6,
        SimmVersion::V2_7 => &SIMM_V2_7,
        SimmVersion::V2_8 => &SIMM_V2_8,
    }
}

/// Returns the 6x6 cross-risk-class correlation matrix $\psi^{(v)}$ for `version`
/// in ordering `[IR, CreditQ, CreditNonQ, Equity, Commodity, FX]`.
#[inline]
pub fn simm_cross_risk_class_psi(version: SimmVersion) -> [[f64; 6]; 6] {
    params_for(version).psi
}

// ---------------------------------------------------------------------------
// AD-Safe Scalar Helpers & Label/Bucket Parsers
// ---------------------------------------------------------------------------

/// SIMM uses K_i² for diagonal terms and 2ρ_ij S_i S_j for cross terms.
/// Preserve the summation order for ordinary weights. For extreme weights,
/// lift the K and S blocks together with the scaled SA-CVA norm.
fn simm_norm<T: Real>(
    n: usize,
    terms: impl Fn(usize) -> (T, T),
    cross: impl Fn(usize, usize, T, T) -> Result<T, CrifSimmError>,
) -> Result<T, CrifSimmError> {
    let overflow = || CrifSimmError::NonFiniteInput("SIMM quadratic margin".into());
    // At a nonzero single exposure the norm is linear on each side.
    // Squaring and taking a square root can manufacture large curvature.
    if n == 1 {
        let k = terms(0).0;
        if k.val() != 0. {
            return k.all_lanes_finite().then(|| abs_ad(k)).ok_or_else(overflow);
        }
    }
    if crate::saccr::wide_weights((0..n).map(|i| terms(i).0.val())) {
        let mut corr = Vec::with_capacity(n);
        for i in 0..n {
            let mut row = Vec::with_capacity(i);
            for j in 0..i {
                row.push(cross(i, j, T::one(), T::from_f64(0.5))?);
            }
            corr.push(row);
        }
        return crate::sa_cva::quadratic_norm_v16(
            2 * n,
            |i| if i < n { terms(i).0 } else { terms(i - n).1 },
            |i, j| {
                if i == j && i < n {
                    T::one()
                } else if i != j && i >= n && j >= n {
                    corr[i.max(j) - n][i.min(j) - n]
                } else {
                    T::zero()
                }
            },
        )
        .map_err(|_| overflow());
    }
    let mut q = T::zero();
    for i in 0..n {
        let (k, s) = terms(i);
        q += k * k;
        for j in 0..i {
            q += cross(i, j, s, terms(j).1)?;
        }
    }
    if !q.all_lanes_finite() {
        return Err(overflow());
    }
    let norm = if q.val() <= 0. { T::zero() } else { q.sqrt() };
    norm.all_lanes_finite().then_some(norm).ok_or_else(overflow)
}

#[inline]
fn abs_ad<T: Real>(x: T) -> T {
    if x.val() >= 0.0 { x } else { -x }
}

/// AD-safe concentration factor $CR = \max(1, \sqrt{|s| / T_{\text{conc}}})$.
///
/// For $|s| < T_{\text{conc}}$ (including $s = 0$), returns exact constant `1`
/// without evaluating $\sqrt{0}$. Above threshold, preserves full AD derivatives
/// with respect to both sensitivity and threshold.
#[inline]
fn concentration_ratio<T: Real>(net_sensi: T, threshold: T) -> T {
    if (net_sensi.val().abs() / threshold.val()).is_infinite() {
        return abs_ad(net_sensi).sqrt() / threshold.sqrt();
    }
    let ratio = abs_ad(net_sensi) / threshold;
    if ratio.val() > 1.0 {
        ratio.sqrt()
    } else if ratio.val() == 1.0 {
        T::one() + (ratio - T::one()) * 0.25
    } else {
        T::one()
    }
}

/// Concentration correlation adjustment $g_{bc} = \min(CR_b, CR_c) / \max(CR_b, CR_c)$.
#[inline]
fn concentration_corr_ratio<T: Real>(cr_a: T, cr_b: T) -> T {
    if cr_a.val() < cr_b.val() {
        cr_a / cr_b
    } else if cr_b.val() < cr_a.val() {
        cr_b / cr_a
    } else {
        T::one()
    }
}

#[inline]
fn clamp_sb<T: Real>(sum_ws: T, k_b: T) -> T {
    if sum_ws.val() > k_b.val() {
        k_b
    } else if sum_ws.val() < -k_b.val() {
        -k_b
    } else {
        sum_ws
    }
}

/// ISDA SIMM curvature scaling function $\mathrm{SF}(t) = 0.5 \min(1, 14 / t)$ for $t$ in days.
#[inline]
pub fn simm_curvature_scale_factor(days: f64) -> f64 {
    if !days.is_finite() || days <= 0.0 {
        return 0.5;
    }
    0.5 * (14.0 / days).min(1.0)
}

#[inline]
fn simm_curvature_lambda<T: Real>(theta: T) -> T {
    let q2_minus_1 = Q_995 * Q_995 - 1.0;
    T::from_f64(q2_minus_1) * (T::one() + theta) - theta
}

const IR_TENOR_LABELS: [&str; 12] = [
    "2w", "1m", "3m", "6m", "1y", "2y", "3y", "5y", "10y", "15y", "20y", "30y",
];
const CREDIT_TENOR_LABELS: [&str; 5] = ["1y", "2y", "3y", "5y", "10y"];

fn parse_ir_tenor_idx(label: &str) -> Option<usize> {
    let key = label.trim().to_ascii_lowercase();
    IR_TENOR_LABELS.iter().position(|&t| t == key)
}

fn parse_ir_tenor_checked(rt: CrifRiskType, label: &str) -> Result<usize, CrifSimmError> {
    parse_ir_tenor_idx(label).ok_or_else(|| CrifSimmError::UnknownLabel {
        risk_type: rt,
        label: label.to_string(),
    })
}

fn curvature_days(rt: CrifRiskType, label: &str) -> Result<f64, CrifSimmError> {
    let key = label.trim().to_ascii_lowercase();
    let days = match rt {
        CrifRiskType::CreditVol | CrifRiskType::CreditVolNonQ => CREDIT_TENOR_LABELS
            .iter()
            .position(|&t| t == key)
            .map(|i| CREDIT_TENOR_DAYS[i]),
        _ => IR_TENOR_LABELS
            .iter()
            .position(|&t| t == key)
            .map(|i| IR_TENOR_DAYS[i]),
    };
    days.ok_or_else(|| CrifSimmError::UnknownLabel {
        risk_type: rt,
        label: label.to_string(),
    })
}

fn ir_volatility_bucket_idx(
    qualifier: &str,
    explicit_bucket: &str,
) -> Result<usize, CrifSimmError> {
    match explicit_bucket.trim() {
        "" => {}
        "1" => return Ok(0),
        "2" => return Ok(1),
        "3" => return Ok(2),
        b => {
            return Err(CrifSimmError::UnknownBucket {
                risk_type: CrifRiskType::IRCurve,
                bucket: b.to_string(),
            });
        }
    }
    match qualifier.trim().to_ascii_uppercase().as_str() {
        "USD" | "EUR" | "GBP" | "AUD" | "CAD" | "CHF" | "DKK" | "HKD" | "KRW" | "NOK" | "NZD"
        | "SEK" | "SGD" | "TWD" => Ok(0),
        "JPY" => Ok(1),
        _ => Ok(2),
    }
}

fn ir_conc_category_idx(ccy: &str) -> usize {
    match ccy.trim().to_ascii_uppercase().as_str() {
        "USD" | "EUR" | "GBP" => 1,
        "AUD" | "CAD" | "CHF" | "DKK" | "HKD" | "KRW" | "NOK" | "NZD" | "SEK" | "SGD" | "TWD" => 2,
        "JPY" => 3,
        _ => 0,
    }
}

fn fx_conc_category_idx(ccy: &str) -> usize {
    match ccy.trim().to_ascii_uppercase().as_str() {
        "USD" | "EUR" | "JPY" | "GBP" | "AUD" | "CHF" | "CAD" => 0,
        "BRL" | "CNY" | "HKD" | "INR" | "KRW" | "MXN" | "NOK" | "NZD" | "RUB" | "SEK" | "SGD"
        | "TRY" | "ZAR" => 1,
        _ => 2,
    }
}

fn fx_vol_conc_pair_idx(ccy1: &str, ccy2: &str) -> usize {
    let (c1, c2) = (fx_conc_category_idx(ccy1), fx_conc_category_idx(ccy2));
    match if c1 <= c2 { (c1, c2) } else { (c2, c1) } {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

fn fx_vol_group(params: &SimmParams, ccy: &str) -> usize {
    let upper = ccy.trim().to_ascii_uppercase();
    usize::from(params.fx_high_vol_ccys.contains(&upper.as_str()))
}

pub(crate) fn iso_code(ccy: &str) -> Option<String> {
    let code = ccy.trim();
    (code.len() == 3 && code.bytes().all(|b| b.is_ascii_alphabetic()))
        .then(|| code.to_ascii_uppercase())
}

pub(crate) fn normalized_simm_code(ccy: &str) -> Option<String> {
    let code = iso_code(ccy)?;
    Some(if code == "CNH" { "CNY".into() } else { code })
}

// Normalize each source before applying path overrides. CNH and CNY
// may have distinct spot quotes even when they share a SIMM risk factor.
pub(crate) fn checked_fx_map<T: Real, E>(
    rates: &BTreeMap<String, T>,
    invalid_code: impl Fn(String) -> E,
    invalid_rate: impl Fn(String) -> E,
    conflict: impl Fn(String) -> E,
) -> Result<Cow<'_, BTreeMap<String, T>>, E> {
    let canonical = rates
        .keys()
        .all(|s| s.len() == 3 && s.bytes().all(|b| b.is_ascii_uppercase()));
    let mut normalized = BTreeMap::new();
    for (ccy, &rate) in rates {
        let code = if canonical {
            None
        } else {
            Some(iso_code(ccy).ok_or_else(|| invalid_code(ccy.clone()))?)
        };
        if !rate.all_lanes_finite() || rate.val() <= 0. {
            return Err(invalid_rate(code.unwrap_or_else(|| ccy.clone())));
        }
        if let Some(code) = code
            && let Some(previous) = normalized.insert(code, rate)
            && !previous.same_value_and_risk(&rate)
        {
            return Err(conflict(format!("conflicting FX quotes for '{ccy}'")));
        }
    }
    Ok(if canonical {
        Cow::Borrowed(rates)
    } else {
        Cow::Owned(normalized)
    })
}

pub(crate) fn parse_fx_pair(pair: &str) -> Result<(String, String), CrifSimmError> {
    let trimmed = pair.trim().to_ascii_uppercase();
    let (raw1, raw2) = if trimmed.len() == 6 && trimmed.bytes().all(|b| b.is_ascii_alphabetic()) {
        (&trimmed[..3], &trimmed[3..6])
    } else if trimmed.len() == 7
        && matches!(trimmed.as_bytes()[3], b'/' | b'-')
        && trimmed[..3].bytes().all(|b| b.is_ascii_alphabetic())
        && trimmed[4..7].bytes().all(|b| b.is_ascii_alphabetic())
    {
        (&trimmed[..3], &trimmed[4..7])
    } else {
        return Err(CrifSimmError::InvalidRecord(format!(
            "FXVol qualifier '{pair}' must be a 6-letter ISO currency pair"
        )));
    };
    let currency = |s| {
        normalized_simm_code(s).ok_or_else(|| {
            CrifSimmError::InvalidRecord(format!("invalid FXVol currency in '{pair}'"))
        })
    };
    let c1 = currency(raw1)?;
    let c2 = currency(raw2)?;
    if c1 == c2 {
        return Err(CrifSimmError::InvalidRecord(format!(
            "FXVol qualifier '{pair}' must reference two distinct currencies"
        )));
    }
    if c1 <= c2 { Ok((c1, c2)) } else { Ok((c2, c1)) }
}

pub(crate) fn canonical_tenor(rt: CrifRiskType, label: &str) -> Result<String, CrifSimmError> {
    let key = label.trim().to_ascii_lowercase();
    let valid = match rt {
        CrifRiskType::CreditQ
        | CrifRiskType::CreditVol
        | CrifRiskType::CreditNonQ
        | CrifRiskType::CreditVolNonQ => CREDIT_TENOR_LABELS.contains(&key.as_str()),
        CrifRiskType::IRCurve
        | CrifRiskType::IRVol
        | CrifRiskType::InflationVol
        | CrifRiskType::EquityVol
        | CrifRiskType::CommodityVol
        | CrifRiskType::FXVol => IR_TENOR_LABELS.contains(&key.as_str()),
        _ => return Ok(String::new()),
    };
    if valid {
        Ok(key)
    } else {
        Err(CrifSimmError::UnknownLabel {
            risk_type: rt,
            label: key,
        })
    }
}

pub(crate) fn canonical_bucket(rt: CrifRiskType, raw: &str) -> Result<String, CrifSimmError> {
    use CrifRiskType::*;
    let bucket = raw.trim();
    let max = match rt {
        IRCurve => {
            if !bucket.is_empty() {
                ir_volatility_bucket_idx("", bucket)?;
            }
            return Ok(bucket.to_string());
        }
        CreditVol | CreditVolNonQ if bucket.is_empty() => return Ok("1".to_string()),
        CreditQ | CreditVol | Equity | EquityVol => 12,
        CreditNonQ | CreditVolNonQ => 2,
        Commodity | CommodityVol => 17,
        _ => return Ok(String::new()),
    };
    if !matches!(rt, Commodity | CommodityVol) && bucket.eq_ignore_ascii_case("residual") {
        return Ok("Residual".to_string());
    }
    Ok((parse_bucket_idx(rt, bucket, max, false)? + 1).to_string())
}

fn parse_bucket_idx(
    rt: CrifRiskType,
    bucket: &str,
    max: usize,
    allow_residual: bool,
) -> Result<usize, CrifSimmError> {
    if allow_residual && bucket == "Residual" {
        return Ok(max);
    }
    match bucket.parse::<usize>() {
        Ok(n) if (1..=max).contains(&n) => Ok(n - 1),
        _ => Err(CrifSimmError::UnknownBucket {
            risk_type: rt,
            bucket: bucket.to_string(),
        }),
    }
}

#[inline]
fn entries_slice<T: Real>(
    map: &BTreeMap<CrifRiskType, Vec<NetEntry<T>>>,
    rt: CrifRiskType,
) -> &[NetEntry<T>] {
    map.get(&rt).map(Vec::as_slice).unwrap_or(&[])
}

#[inline]
fn curvature_charge<T: Real>(sum_cvr: T, sum_abs_cvr: T, k_agg: T) -> T {
    if sum_abs_cvr.val() <= 0.0 {
        return T::zero();
    }
    let ratio = sum_cvr / sum_abs_cvr;
    let theta = if ratio.val() < 0.0 { ratio } else { T::zero() };
    let raw = sum_cvr + simm_curvature_lambda(theta) * k_agg;
    if raw.val() > 0.0 { raw } else { T::zero() }
}

fn agg_ir_buckets_with_cr<T: Real>(ks: &[(T, T, T)], inter_corr: f64) -> Result<T, CrifSimmError> {
    simm_norm(
        ks.len(),
        |i| (ks[i].0, ks[i].1),
        |i, j, a, b| {
            Ok(T::from_f64(2. * inter_corr) * concentration_corr_ratio(ks[i].2, ks[j].2) * a * b)
        },
    )
}

// ---------------------------------------------------------------------------
// Internal Aggregated CRIF Sensitivity Representation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AggKey {
    risk_type: CrifRiskType,
    bucket: String,
    qualifier: String,
    label1: String,
    label2: String,
}

#[derive(Clone, Debug)]
struct NetEntry<T: Real> {
    bucket: String,
    qualifier: String,
    label1: String,
    label2: String,
    amount: T,
}

fn lookup_fx_to_calc<T: Real>(
    ccy: &str,
    calc_ccy: &str,
    fx_to_calc_ccy: &BTreeMap<String, T>,
) -> Result<T, CrifSimmError> {
    let trimmed = ccy.trim();
    if trimmed.is_empty() {
        return Err(CrifSimmError::MissingFxRate("empty currency code".into()));
    }
    if trimmed.eq_ignore_ascii_case(calc_ccy) {
        return Ok(T::one());
    }
    if let Some(&rate) = fx_to_calc_ccy
        .get(trimmed)
        .or_else(|| fx_to_calc_ccy.get(&trimmed.to_ascii_uppercase()))
    {
        return Ok(rate);
    }
    if trimmed.eq_ignore_ascii_case("CNH") {
        return lookup_fx_to_calc("CNY", calc_ccy, fx_to_calc_ccy);
    }
    Err(CrifSimmError::MissingFxRate(trimmed.to_string()))
}

#[inline]
fn sym_corr<const N: usize>(tri: &[f64], i: usize, j: usize) -> f64 {
    if i == j {
        1.0
    } else {
        let (r, c) = if i < j { (i, j) } else { (j, i) };
        tri[r * N - r * (r + 1) / 2 + (c - r - 1)]
    }
}

fn ir_vol_norm<T: Real>(
    items: &[(usize, T)],
    inflation: Option<T>,
    params: &SimmParams,
    squared: bool,
) -> Result<T, CrifSimmError> {
    simm_norm(
        items.len() + usize::from(inflation.is_some()),
        |i| {
            let v = items
                .get(i)
                .map_or_else(|| inflation.expect("last inflation term"), |x| x.1);
            (v, v)
        },
        |i, j, a, b| {
            let rho = if i == items.len() {
                params.inf_vol_corr
            } else {
                sym_corr::<12>(&params.ir_tenor_corr, items[i].0, items[j].0)
            };
            let c = T::from_f64(2. * if squared { rho * rho } else { rho });
            Ok(if i == items.len() {
                c * b * a
            } else {
                c * a * b
            })
        },
    )
}

fn agg_non_ir_buckets<T: Real>(
    buckets: &[(String, T, T)],
    rt: CrifRiskType,
    params: &SimmParams,
    sq: bool,
) -> Result<T, CrifSimmError> {
    simm_norm(
        buckets.len(),
        |i| (buckets[i].1, buckets[i].2),
        |i, j, a, b| {
            let g = inter_bucket_corr_non_ir(rt, &buckets[i].0, &buckets[j].0, params)?;
            Ok(T::from_f64(2. * if sq { g * g } else { g }) * a * b)
        },
    )
}

fn group_non_ir_by_bucket<'a, T: Real>(
    rt: CrifRiskType,
    entries: &'a [NetEntry<T>],
    calc_ccy: &str,
) -> BTreeMap<String, Vec<&'a NetEntry<T>>> {
    let mut by_bucket: BTreeMap<String, Vec<&'a NetEntry<T>>> = BTreeMap::new();
    for e in entries {
        if rt == CrifRiskType::FX && e.qualifier.eq_ignore_ascii_case(calc_ccy) {
            continue;
        }
        let b_key = match rt {
            CrifRiskType::FX | CrifRiskType::FXVol | CrifRiskType::BaseCorr => String::new(),
            _ => e.bucket.clone(),
        };
        by_bucket.entry(b_key).or_default().push(e);
    }
    by_bucket
}

// ---------------------------------------------------------------------------
// Risk-Class Margin Kernels
// ---------------------------------------------------------------------------

fn compute_ir_delta<T: Real>(
    entries: &BTreeMap<CrifRiskType, Vec<NetEntry<T>>>,
    params: &SimmParams,
    usd_to_calc: T,
) -> Result<T, CrifSimmError> {
    let ir_entries = entries_slice(entries, CrifRiskType::IRCurve);
    let inf_entries = entries_slice(entries, CrifRiskType::Inflation);
    let xccy_entries = entries_slice(entries, CrifRiskType::XCcyBasis);
    if ir_entries.is_empty() && inf_entries.is_empty() && xccy_entries.is_empty() {
        return Ok(T::zero());
    }

    let currencies: BTreeSet<&str> = ir_entries
        .iter()
        .chain(inf_entries)
        .chain(xccy_entries)
        .map(|e| e.qualifier.as_str())
        .collect();

    let mut ks: Vec<(T, T, T)> = Vec::with_capacity(currencies.len()); // (K_b, S_b, CR_b)

    for ccy in currencies {
        let ir_c: Vec<&NetEntry<T>> = ir_entries.iter().filter(|e| e.qualifier == ccy).collect();
        let inf_c: Vec<&NetEntry<T>> = inf_entries.iter().filter(|e| e.qualifier == ccy).collect();
        let xccy_c: Vec<&NetEntry<T>> =
            xccy_entries.iter().filter(|e| e.qualifier == ccy).collect();

        // Concentration risk sums IRCurve + Inflation (excluding XCcyBasis per ISDA SIMM).
        let conc_sum = net_sensitivities(ir_c.iter().chain(&inf_c).map(|e| e.amount));
        let thr_usd = params.conc_ir[ir_conc_category_idx(ccy)] * 1_000_000.0;
        let cr_b = concentration_ratio(conc_sum, T::from_f64(thr_usd) * usd_to_calc);

        let mut ir_ws: Vec<(usize, &str, T)> = Vec::with_capacity(ir_c.len());
        let mut sum_ws = OrderedRiskSum::default();
        for e in &ir_c {
            let b_idx = ir_volatility_bucket_idx(ccy, &e.bucket)?;
            let t_idx = parse_ir_tenor_checked(CrifRiskType::IRCurve, &e.label1)?;
            let ws = e.amount * T::from_f64(params.ir_rw[b_idx][t_idx]) * cr_b;
            sum_ws.add(ws);
            ir_ws.push((t_idx, e.label2.as_str(), ws));
        }

        let tenor_count = ir_ws.len();
        if !inf_c.is_empty() {
            let inf_net = net_sensitivities(inf_c.iter().map(|e| e.amount));
            let weight = inf_net * T::from_f64(params.inflation_rw) * cr_b;
            sum_ws.add(weight);
            ir_ws.push((0, "", weight));
        }
        let xccy_index = ir_ws.len();
        if !xccy_c.is_empty() {
            // Cross-currency basis is exempt from concentration risk.
            let xccy_net = net_sensitivities(xccy_c.iter().map(|e| e.amount));
            let weight = xccy_net * T::from_f64(params.xccy_basis_rw);
            sum_ws.add(weight);
            ir_ws.push((0, "", weight));
        }
        let k_b = simm_norm(
            ir_ws.len(),
            |i| (ir_ws[i].2, ir_ws[i].2),
            |i, j, a, b| {
                let rho = if i == xccy_index {
                    params.xccy_corr
                } else if i == tenor_count {
                    params.inf_corr
                } else {
                    let (ti, l2i, _) = ir_ws[i];
                    let (tj, l2j, _) = ir_ws[j];
                    let phi = if l2i == l2j {
                        1.
                    } else {
                        params.ir_sub_curve_corr
                    };
                    phi * sym_corr::<12>(&params.ir_tenor_corr, ti, tj)
                };
                let c = T::from_f64(2. * rho);
                Ok(if i >= tenor_count {
                    c * b * a
                } else {
                    c * a * b
                })
            },
        )?;
        ks.push((k_b, clamp_sb(sum_ws.value(), k_b), cr_b));
    }
    agg_ir_buckets_with_cr(&ks, params.ir_inter_ccy_corr)
}

fn compute_ir_vega<T: Real>(
    entries: &BTreeMap<CrifRiskType, Vec<NetEntry<T>>>,
    params: &SimmParams,
    usd_to_calc: T,
) -> Result<T, CrifSimmError> {
    let ir_v = entries_slice(entries, CrifRiskType::IRVol);
    let inf_v = entries_slice(entries, CrifRiskType::InflationVol);
    if ir_v.is_empty() && inf_v.is_empty() {
        return Ok(T::zero());
    }

    let currencies: BTreeSet<&str> = ir_v
        .iter()
        .chain(inf_v)
        .map(|e| e.qualifier.as_str())
        .collect();
    let mut ks: Vec<(T, T, T)> = Vec::with_capacity(currencies.len());

    for ccy in currencies {
        let ir_c: Vec<&NetEntry<T>> = ir_v.iter().filter(|e| e.qualifier == ccy).collect();
        let inf_c: Vec<&NetEntry<T>> = inf_v.iter().filter(|e| e.qualifier == ccy).collect();

        let conc_sum = net_sensitivities(ir_c.iter().chain(&inf_c).map(|e| e.amount));
        let thr_usd = params.conc_ir_vol[ir_conc_category_idx(ccy)] * 1_000_000.0;
        let vcr = concentration_ratio(conc_sum, T::from_f64(thr_usd) * usd_to_calc);

        let mut ir_ws: Vec<(usize, T)> = Vec::with_capacity(ir_c.len());
        let mut sum_ws = OrderedRiskSum::default();
        for e in &ir_c {
            let t_idx = parse_ir_tenor_checked(CrifRiskType::IRVol, &e.label1)?;
            let ws = e.amount * T::from_f64(params.ir_vol_rw) * vcr;
            sum_ws.add(ws);
            ir_ws.push((t_idx, ws));
        }

        let inflation = if inf_c.is_empty() {
            None
        } else {
            let inf_ws = net_sensitivities(inf_c.iter().map(|e| e.amount))
                * T::from_f64(params.ir_vol_rw)
                * vcr;
            sum_ws.add(inf_ws);
            Some(inf_ws)
        };
        let k_b = ir_vol_norm(&ir_ws, inflation, params, false)?;
        ks.push((k_b, clamp_sb(sum_ws.value(), k_b), vcr));
    }
    agg_ir_buckets_with_cr(&ks, params.ir_inter_ccy_corr)
}

fn compute_ir_curvature<T: Real>(
    entries: &BTreeMap<CrifRiskType, Vec<NetEntry<T>>>,
    params: &SimmParams,
    side: SimmSide,
) -> Result<T, CrifSimmError> {
    let ir_v = entries_slice(entries, CrifRiskType::IRVol);
    let inf_v = entries_slice(entries, CrifRiskType::InflationVol);
    if ir_v.is_empty() && inf_v.is_empty() {
        return Ok(T::zero());
    }

    let sign = if side == SimmSide::Call {
        T::one()
    } else {
        -T::one()
    };
    let currencies: BTreeSet<&str> = ir_v
        .iter()
        .chain(inf_v)
        .map(|e| e.qualifier.as_str())
        .collect();

    let mut sum_cvr = OrderedRiskSum::default();
    let mut sum_abs_cvr = T::zero();
    let mut ks: Vec<(T, T)> = Vec::with_capacity(currencies.len());

    for ccy in currencies {
        let ir_c: Vec<&NetEntry<T>> = ir_v.iter().filter(|e| e.qualifier == ccy).collect();
        let inf_c: Vec<&NetEntry<T>> = inf_v.iter().filter(|e| e.qualifier == ccy).collect();

        let mut ir_cvr: Vec<(usize, T)> = Vec::with_capacity(ir_c.len());
        let mut bucket_sum = OrderedRiskSum::default();
        for e in &ir_c {
            let t_idx = parse_ir_tenor_checked(CrifRiskType::IRVol, &e.label1)?;
            let cvr =
                e.amount * sign * T::from_f64(simm_curvature_scale_factor(IR_TENOR_DAYS[t_idx]));
            bucket_sum.add(cvr);
            sum_cvr.add(cvr);
            sum_abs_cvr += abs_ad(cvr);
            ir_cvr.push((t_idx, cvr));
        }

        let inflation = if inf_c.is_empty() {
            None
        } else {
            let mut inf_cvr = OrderedRiskSum::default();
            for e in &inf_c {
                let sf = simm_curvature_scale_factor(curvature_days(
                    CrifRiskType::InflationVol,
                    &e.label1,
                )?);
                inf_cvr.add(e.amount * sign * T::from_f64(sf));
            }
            let inf_cvr = inf_cvr.value();
            bucket_sum.add(inf_cvr);
            sum_cvr.add(inf_cvr);
            sum_abs_cvr += abs_ad(inf_cvr);
            Some(inf_cvr)
        };
        let k_b = ir_vol_norm(&ir_cvr, inflation, params, true)?;
        ks.push((k_b, clamp_sb(bucket_sum.value(), k_b)));
    }

    let g_sq = params.ir_inter_ccy_corr * params.ir_inter_ccy_corr;
    let k_agg = simm_norm(
        ks.len(),
        |i| ks[i],
        |_, _, a, b| Ok(T::from_f64(2. * g_sq) * a * b),
    )?;
    let scaling = 1.0 / (params.hvr_ir * params.hvr_ir);
    Ok(curvature_charge(sum_cvr.value(), sum_abs_cvr, k_agg) * T::from_f64(scaling))
}

fn risk_weight_non_ir(
    rt: CrifRiskType,
    bucket: &str,
    qualifier: &str,
    calc_ccy: &str,
    params: &SimmParams,
) -> Result<f64, CrifSimmError> {
    match rt {
        CrifRiskType::CreditQ => Ok(params.credit_q_rw[parse_bucket_idx(rt, bucket, 12, true)?]),
        CrifRiskType::CreditNonQ => {
            Ok(params.credit_non_q_rw[parse_bucket_idx(rt, bucket, 2, true)?])
        }
        CrifRiskType::CreditVol | CrifRiskType::CreditVolNonQ => Ok(params.credit_vol_rw),
        CrifRiskType::Equity => Ok(params.equity_rw[parse_bucket_idx(rt, bucket, 12, true)?]),
        CrifRiskType::EquityVol => {
            Ok(params.equity_vol_rw[parse_bucket_idx(rt, bucket, 12, true)?])
        }
        CrifRiskType::Commodity => {
            Ok(params.commodity_rw[parse_bucket_idx(rt, bucket, 17, false)?])
        }
        CrifRiskType::CommodityVol => Ok(params.commodity_vol_rw),
        CrifRiskType::FX => {
            Ok(params.fx_rw[fx_vol_group(params, calc_ccy)][fx_vol_group(params, qualifier)])
        }
        CrifRiskType::FXVol => Ok(params.fx_vol_rw),
        CrifRiskType::BaseCorr => Ok(params.base_corr_rw),
        _ => Err(CrifSimmError::InvalidRecord(format!(
            "unexpected non-IR risk type {rt:?}"
        ))),
    }
}

fn vega_sigma_and_hvr(
    rt: CrifRiskType,
    bucket: &str,
    qualifier: &str,
    params: &SimmParams,
) -> Result<(f64, f64), CrifSimmError> {
    match rt {
        CrifRiskType::EquityVol => Ok((
            SIGMA_MULTIPLIER_10D * params.equity_rw[parse_bucket_idx(rt, bucket, 12, true)?],
            params.hvr_equity,
        )),
        CrifRiskType::CommodityVol => Ok((
            SIGMA_MULTIPLIER_10D * params.commodity_rw[parse_bucket_idx(rt, bucket, 17, false)?],
            params.hvr_commodity,
        )),
        CrifRiskType::FXVol => {
            let (c1, c2) = parse_fx_pair(qualifier)?;
            Ok((
                SIGMA_MULTIPLIER_10D
                    * params.fx_rw[fx_vol_group(params, &c1)][fx_vol_group(params, &c2)],
                params.hvr_fx,
            ))
        }
        _ => Ok((1.0, 1.0)),
    }
}

fn conc_threshold_usd_non_ir(
    rt: CrifRiskType,
    bucket: &str,
    qualifier: &str,
    params: &SimmParams,
) -> Result<Option<f64>, CrifSimmError> {
    let m = match rt {
        CrifRiskType::CreditQ => params.conc_credit_q[parse_bucket_idx(rt, bucket, 12, true)?],
        CrifRiskType::CreditNonQ => {
            params.conc_credit_non_q[parse_bucket_idx(rt, bucket, 2, true)?]
        }
        CrifRiskType::CreditVol => params.conc_credit_vol,
        CrifRiskType::CreditVolNonQ => params.conc_credit_vol_non_q,
        CrifRiskType::Equity => params.conc_equity[parse_bucket_idx(rt, bucket, 12, true)?],
        CrifRiskType::EquityVol => params.conc_equity_vol[parse_bucket_idx(rt, bucket, 12, true)?],
        CrifRiskType::Commodity => params.conc_commodity[parse_bucket_idx(rt, bucket, 17, false)?],
        CrifRiskType::CommodityVol => {
            params.conc_commodity_vol[parse_bucket_idx(rt, bucket, 17, false)?]
        }
        CrifRiskType::FX => params.conc_fx[fx_conc_category_idx(qualifier)],
        CrifRiskType::FXVol => {
            let (c1, c2) = parse_fx_pair(qualifier)?;
            params.conc_fx_vol[fx_vol_conc_pair_idx(&c1, &c2)]
        }
        _ => return Ok(None),
    };
    Ok(Some(m * 1_000_000.0))
}

fn intra_bucket_corr_non_ir(
    rt: CrifRiskType,
    bucket: &str,
    a: &NetEntry<impl Real>,
    b: &NetEntry<impl Real>,
    calc_ccy: &str,
    params: &SimmParams,
) -> Result<f64, CrifSimmError> {
    if a.qualifier == b.qualifier && a.label1 == b.label1 && a.label2 == b.label2 {
        return Ok(1.0);
    }
    match rt {
        CrifRiskType::CreditQ | CrifRiskType::CreditVol => Ok(if bucket == "Residual" {
            params.crq_res_intra
        } else if a.qualifier == b.qualifier {
            params.crq_same_intra
        } else {
            params.crq_diff_intra
        }),
        CrifRiskType::CreditNonQ | CrifRiskType::CreditVolNonQ => Ok(if bucket == "Residual" {
            params.crnq_res_intra
        } else if !a.label2.is_empty() || !b.label2.is_empty() {
            if a.label2 == b.label2 {
                params.crnq_same_intra
            } else {
                params.crnq_diff_intra
            }
        } else if a.qualifier == b.qualifier {
            params.crnq_same_intra
        } else {
            params.crnq_diff_intra
        }),
        CrifRiskType::Equity | CrifRiskType::EquityVol => {
            if a.qualifier == b.qualifier {
                Ok(1.0)
            } else if bucket == "Residual" {
                Ok(0.0)
            } else {
                Ok(params.eq_intra[parse_bucket_idx(rt, bucket, 12, true)?])
            }
        }
        CrifRiskType::Commodity | CrifRiskType::CommodityVol => {
            if a.qualifier == b.qualifier {
                Ok(1.0)
            } else {
                Ok(params.com_intra[parse_bucket_idx(rt, bucket, 17, false)?])
            }
        }
        CrifRiskType::FX => {
            if a.qualifier == b.qualifier {
                return Ok(1.0);
            }
            let (g1, g2) = (
                fx_vol_group(params, &a.qualifier),
                fx_vol_group(params, &b.qualifier),
            );
            Ok(if fx_vol_group(params, calc_ccy) == 0 {
                params.fx_reg_corr[g1][g2]
            } else {
                params.fx_high_corr[g1][g2]
            })
        }
        CrifRiskType::FXVol => Ok(if a.qualifier == b.qualifier {
            1.0
        } else {
            params.fx_vol_corr
        }),
        CrifRiskType::BaseCorr => Ok(params.base_corr_corr),
        _ => Ok(0.0),
    }
}

fn inter_bucket_corr_non_ir(
    rt: CrifRiskType,
    b1: &str,
    b2: &str,
    params: &SimmParams,
) -> Result<f64, CrifSimmError> {
    if b1 == b2 {
        return Ok(1.0);
    }
    if b1 == "Residual" || b2 == "Residual" {
        return Ok(0.0);
    }
    match rt {
        CrifRiskType::CreditQ | CrifRiskType::CreditVol => Ok(sym_corr::<12>(
            &params.crq_inter,
            parse_bucket_idx(rt, b1, 12, true)?,
            parse_bucket_idx(rt, b2, 12, true)?,
        )),
        CrifRiskType::CreditNonQ | CrifRiskType::CreditVolNonQ => Ok(params.crnq_inter),
        CrifRiskType::Equity | CrifRiskType::EquityVol => Ok(sym_corr::<12>(
            &params.eq_inter,
            parse_bucket_idx(rt, b1, 12, true)?,
            parse_bucket_idx(rt, b2, 12, true)?,
        )),
        CrifRiskType::Commodity | CrifRiskType::CommodityVol => Ok(sym_corr::<17>(
            &params.com_inter,
            parse_bucket_idx(rt, b1, 17, false)?,
            parse_bucket_idx(rt, b2, 17, false)?,
        )),
        _ => Ok(0.0),
    }
}

fn compute_non_ir_delta_or_vega<T: Real>(
    rt: CrifRiskType,
    entries: &[NetEntry<T>],
    calc_ccy: &str,
    params: &SimmParams,
    usd_to_calc: T,
) -> Result<T, CrifSimmError> {
    if entries.is_empty() {
        return Ok(T::zero());
    }

    let by_bucket = group_non_ir_by_bucket(rt, entries, calc_ccy);
    if by_bucket.is_empty() {
        return Ok(T::zero());
    }

    let mut non_res_buckets: Vec<(String, T, T)> = Vec::new();
    let mut residual_k = T::zero();

    for (bucket, b_entries) in &by_bucket {
        let mut ws_list: Vec<(&NetEntry<T>, T, T)> = Vec::with_capacity(b_entries.len());
        let mut sum_ws = OrderedRiskSum::default();
        // AggKey orders each bucket by qualifier, then tenor.
        for group in b_entries.chunk_by(|a, b| a.qualifier == b.qualifier) {
            let qual = &group[0].qualifier;
            let net = net_sensitivities(group.iter().map(|e| e.amount));
            let rw = risk_weight_non_ir(rt, bucket, qual, calc_ccy, params)?;
            let (sigma, hvr) = vega_sigma_and_hvr(rt, bucket, qual, params)?;
            let cr = match conc_threshold_usd_non_ir(rt, bucket, qual, params)? {
                Some(thr) => concentration_ratio(
                    net * T::from_f64(sigma * hvr),
                    T::from_f64(thr) * usd_to_calc,
                ),
                None => T::one(),
            };
            let mut add = |entry, amount: T| {
                let ws = amount * T::from_f64(rw * sigma * hvr) * cr;
                sum_ws.add(ws);
                ws_list.push((entry, ws, cr));
            };
            if rt.nets_vega_tenors() {
                add(group[0], net);
            } else {
                for &e in group {
                    add(e, e.amount);
                }
            }
        }

        let k_b = simm_norm(
            ws_list.len(),
            |i| (ws_list[i].1, ws_list[i].1),
            |i, j, a, b| {
                let (ei, _, cri) = ws_list[i];
                let (ej, _, crj) = ws_list[j];
                let rho = intra_bucket_corr_non_ir(rt, bucket, ei, ej, calc_ccy, params)?;
                Ok(T::from_f64(2. * rho) * concentration_corr_ratio(cri, crj) * a * b)
            },
        )?;
        if bucket == "Residual" {
            residual_k = k_b;
        } else {
            non_res_buckets.push((bucket.clone(), k_b, clamp_sb(sum_ws.value(), k_b)));
        }
    }
    Ok(agg_non_ir_buckets(&non_res_buckets, rt, params, false)? + residual_k)
}

fn compute_non_ir_curvature<T: Real>(
    rt: CrifRiskType,
    entries: &[NetEntry<T>],
    calc_ccy: &str,
    params: &SimmParams,
    side: SimmSide,
) -> Result<T, CrifSimmError> {
    if entries.is_empty() {
        return Ok(T::zero());
    }
    let sign = if side == SimmSide::Call {
        T::one()
    } else {
        -T::one()
    };
    let by_bucket = group_non_ir_by_bucket(rt, entries, calc_ccy);

    let mut non_res: Vec<(String, T, T)> = Vec::new();
    let mut sum_non_res = OrderedRiskSum::default();
    let mut sum_abs_non_res = T::zero();
    let (mut res_k, mut res_sum, mut res_abs_sum) = (T::zero(), T::zero(), T::zero());

    for (bucket, b_entries) in &by_bucket {
        let mut cvr_list: Vec<(&NetEntry<T>, T)> = Vec::with_capacity(b_entries.len());
        let mut b_sum = OrderedRiskSum::default();
        let mut b_abs_sum = T::zero();
        for group in b_entries.chunk_by(|a, b| a.qualifier == b.qualifier) {
            let (sigma, _) = vega_sigma_and_hvr(rt, bucket, &group[0].qualifier, params)?;
            let mut subtotal = OrderedRiskSum::default();
            for &e in group {
                let sf = simm_curvature_scale_factor(curvature_days(rt, &e.label1)?);
                let cvr = if rt == CrifRiskType::EquityVol && bucket == "12" {
                    T::zero()
                } else {
                    e.amount * sign * T::from_f64(sf * sigma)
                };
                if rt.nets_vega_tenors() {
                    subtotal.add(cvr);
                } else {
                    b_sum.add(cvr);
                    subtotal.add(abs_ad(cvr));
                    cvr_list.push((e, cvr));
                }
            }
            let subtotal = subtotal.value();
            if rt.nets_vega_tenors() {
                // Curvature uses a tenor-dependent weight before netting.
                b_sum.add(subtotal);
                cvr_list.push((group[0], subtotal));
            }
            b_abs_sum += abs_ad(subtotal);
        }

        let k_b = simm_norm(
            cvr_list.len(),
            |i| (cvr_list[i].1, cvr_list[i].1),
            |i, j, a, b| {
                let rho = intra_bucket_corr_non_ir(
                    rt,
                    bucket,
                    cvr_list[i].0,
                    cvr_list[j].0,
                    calc_ccy,
                    params,
                )?;
                Ok(T::from_f64(2. * rho * rho) * a * b)
            },
        )?;
        let b_sum = b_sum.value();
        if bucket == "Residual" {
            (res_k, res_sum, res_abs_sum) = (k_b, b_sum, b_abs_sum);
        } else {
            sum_non_res.add(b_sum);
            sum_abs_non_res += b_abs_sum;
            non_res.push((bucket.clone(), k_b, clamp_sb(b_sum, k_b)));
        }
    }

    let k_agg = agg_non_ir_buckets(&non_res, rt, params, true)?;
    Ok(
        curvature_charge(sum_non_res.value(), sum_abs_non_res, k_agg)
            + curvature_charge(res_sum, res_abs_sum, res_k),
    )
}

// ---------------------------------------------------------------------------
// Public CRIF SIMM Portfolio Evaluator
// ---------------------------------------------------------------------------

struct PreparedCrif<T: Real> {
    calc_ccy: String,
    usd_to_calc: T,
    by_pc: BTreeMap<SimmProductClass, BTreeMap<CrifRiskType, Vec<NetEntry<T>>>>,
    pc_multipliers: BTreeMap<SimmProductClass, T>,
    notional_factors: BTreeMap<String, T>,
    notionals: BTreeMap<String, T>,
    fixed_addon: T,
}

fn charge_totals<K: Ord, T: Real>(
    sums: BTreeMap<K, OrderedRiskSum<T>>,
) -> Result<BTreeMap<K, T>, CrifSimmError> {
    sums.into_iter()
        .map(|(key, sum)| {
            let value = sum.uncompensated_value();
            if !value.all_lanes_finite() {
                return Err(CrifSimmError::NonFiniteInput(
                    "aggregate margin amount".into(),
                ));
            }
            Ok((key, value))
        })
        .collect()
}

#[inline]
fn check_non_neg<T: Real>(label: &str, v: T) -> Result<(), CrifSimmError> {
    if v.val() < 0.0 {
        return Err(CrifSimmError::InvalidRecord(format!(
            "{label} must be non-negative, got {}",
            v.val()
        )));
    }
    Ok(())
}

fn same_parameter<T: Real>(existing: T, amount: T) -> bool {
    if existing.has_nonzero_derivative_lanes() || amount.has_nonzero_derivative_lanes() {
        existing.same_value_and_risk(&amount)
    } else {
        (existing.val() - amount.val()).abs() <= 1e-12 * (1. + existing.val().abs())
    }
}

fn prepare_crif<T: Real>(
    records: &[CrifRecord<T>],
    calc_ccy: &str,
    fx_to_calc_ccy: &BTreeMap<String, T>,
) -> Result<PreparedCrif<T>, CrifSimmError> {
    let calc_upper = normalized_simm_code(calc_ccy).ok_or_else(|| {
        CrifSimmError::InvalidRecord(format!(
            "calc_ccy '{calc_ccy}' must be a 3-letter ISO currency code"
        ))
    })?;
    let fx_to_calc_ccy = &*checked_fx_map(
        fx_to_calc_ccy,
        |ccy| CrifSimmError::InvalidRecord(format!("invalid FX currency code '{ccy}'")),
        |ccy| CrifSimmError::InvalidFxRate { ccy },
        CrifSimmError::InvalidRecord,
    )?;

    let mut has_sensitivity = false;
    let mut agg_by_pc: BTreeMap<SimmProductClass, BTreeMap<AggKey, OrderedRiskSum<T>>> =
        BTreeMap::new();
    let mut pc_multipliers: BTreeMap<SimmProductClass, T> = BTreeMap::new();
    let mut notional_factors: BTreeMap<String, T> = BTreeMap::new();
    let mut notionals: BTreeMap<String, OrderedRiskSum<T>> = BTreeMap::new();
    let mut fixed_addon = OrderedRiskSum::default();

    for rec in records {
        if !rec.amount.all_lanes_finite() {
            return Err(CrifSimmError::NonFiniteInput(format!(
                "CRIF record '{}' ({:?})",
                rec.trade_id, rec.risk_type
            )));
        }
        match rec.risk_type {
            CrifRiskType::PV => continue,
            CrifRiskType::ProductClassMultiplier => {
                check_non_neg("ProductClassMultiplier", rec.amount)?;
                let target_pc = if rec.qualifier.trim().is_empty() {
                    rec.product_class
                } else {
                    SimmProductClass::from_label(&rec.qualifier).ok_or_else(|| {
                        CrifSimmError::InvalidRecord(format!(
                            "unknown ProductClassMultiplier qualifier '{}'",
                            rec.qualifier
                        ))
                    })?
                };
                if let Some(&existing) = pc_multipliers.get(&target_pc) {
                    if !same_parameter(existing, rec.amount) {
                        return Err(CrifSimmError::InvalidRecord(format!(
                            "conflicting ProductClassMultiplier values or sensitivities for {target_pc:?}"
                        )));
                    }
                } else {
                    pc_multipliers.insert(target_pc, rec.amount);
                }
            }
            CrifRiskType::AddOnNotionalFactor => {
                check_non_neg("AddOnNotionalFactor", rec.amount)?;
                let qual_key = rec.qualifier.trim().to_string();
                if let Some(&existing) = notional_factors.get(&qual_key) {
                    if !same_parameter(existing, rec.amount) {
                        return Err(CrifSimmError::InvalidRecord(format!(
                            "conflicting AddOnNotionalFactor values or sensitivities for '{qual_key}'"
                        )));
                    }
                } else {
                    notional_factors.insert(qual_key, rec.amount);
                }
            }
            CrifRiskType::Notional => {
                let fx = lookup_fx_to_calc(&rec.amount_ccy, &calc_upper, fx_to_calc_ccy)?;
                notionals
                    .entry(rec.qualifier.trim().to_string())
                    .or_default()
                    .add(abs_ad(rec.amount) * fx);
            }
            CrifRiskType::AddOnFixedAmount => {
                check_non_neg("AddOnFixedAmount", rec.amount)?;
                let fx = lookup_fx_to_calc(&rec.amount_ccy, &calc_upper, fx_to_calc_ccy)?;
                fixed_addon.add(rec.amount * fx);
            }
            rt => {
                has_sensitivity = true;
                let fx = lookup_fx_to_calc(&rec.amount_ccy, &calc_upper, fx_to_calc_ccy)?;
                let qual = match rt {
                    rt if rt.has_currency_qualifier() => normalized_simm_code(&rec.qualifier)
                        .ok_or_else(|| {
                            CrifSimmError::InvalidRecord(format!(
                                "{rt:?} qualifier '{}' must be a 3-letter currency code",
                                rec.qualifier
                            ))
                        })?,
                    CrifRiskType::FXVol => {
                        let (c1, c2) = parse_fx_pair(&rec.qualifier)?;
                        format!("{c1}{c2}")
                    }
                    _ => rec.qualifier.trim().to_string(),
                };
                let bucket = match rt {
                    CrifRiskType::IRCurve => {
                        (ir_volatility_bucket_idx(&qual, &rec.bucket)? + 1).to_string()
                    }
                    _ => canonical_bucket(rt, &rec.bucket)?,
                };
                let has_label2 = matches!(
                    rt,
                    CrifRiskType::IRCurve
                        | CrifRiskType::CreditQ
                        | CrifRiskType::CreditNonQ
                        | CrifRiskType::CreditVolNonQ
                );
                let label1 = canonical_tenor(rt, &rec.label1)?;
                let key = AggKey {
                    risk_type: rt,
                    bucket,
                    qualifier: qual,
                    label1,
                    label2: if has_label2 {
                        rec.label2.trim().to_ascii_lowercase()
                    } else {
                        String::new()
                    },
                };
                agg_by_pc
                    .entry(rec.product_class)
                    .or_default()
                    .entry(key)
                    .or_default()
                    .add(rec.amount * fx);
            }
        }
    }

    let usd_to_calc = if !has_sensitivity || calc_upper == "USD" {
        T::one()
    } else {
        lookup_fx_to_calc("USD", &calc_upper, fx_to_calc_ccy)?
    };

    let mut by_pc: BTreeMap<SimmProductClass, BTreeMap<CrifRiskType, Vec<NetEntry<T>>>> =
        BTreeMap::new();
    for (pc, map) in agg_by_pc {
        let rt_map = by_pc.entry(pc).or_default();
        for (k, net) in map {
            let amount = net.value();
            if !amount.all_lanes_finite() {
                return Err(CrifSimmError::NonFiniteInput("net CRIF sensitivity".into()));
            }
            rt_map.entry(k.risk_type).or_default().push(NetEntry {
                bucket: k.bucket,
                qualifier: k.qualifier,
                label1: k.label1,
                label2: k.label2,
                amount,
            });
        }
    }

    Ok(PreparedCrif {
        calc_ccy: calc_upper,
        usd_to_calc,
        by_pc,
        pc_multipliers,
        notional_factors,
        notionals: charge_totals(notionals)?,
        fixed_addon: fixed_addon.uncompensated_value(),
    })
}

fn eval_non_ir_rc<T: Real>(
    rt_delta: CrifRiskType,
    rt_vol: CrifRiskType,
    with_base_corr: bool,
    rt_map: &BTreeMap<CrifRiskType, Vec<NetEntry<T>>>,
    prepared: &PreparedCrif<T>,
    params: &SimmParams,
    side: SimmSide,
) -> Result<CrifSimmRiskClassBreakdown<T>, CrifSimmError> {
    let dv = |rt, s| {
        compute_non_ir_delta_or_vega(rt, s, &prepared.calc_ccy, params, prepared.usd_to_calc)
    };
    let vol = entries_slice(rt_map, rt_vol);
    let delta = dv(rt_delta, entries_slice(rt_map, rt_delta))?;
    let vega = dv(rt_vol, vol)?;
    let curv = compute_non_ir_curvature(rt_vol, vol, &prepared.calc_ccy, params, side)?;
    let bc = if with_base_corr {
        dv(
            CrifRiskType::BaseCorr,
            entries_slice(rt_map, CrifRiskType::BaseCorr),
        )?
    } else {
        T::zero()
    };
    Ok(CrifSimmRiskClassBreakdown::from_components(
        delta, vega, curv, bc,
    ))
}

fn evaluate_prepared_side<T: Real>(
    prepared: &PreparedCrif<T>,
    version: SimmVersion,
    side: SimmSide,
) -> Result<CrifSimmSideReport<T>, CrifSimmError> {
    let params = params_for(version);
    let mut product_classes = BTreeMap::new();
    let mut simm_base_total = OrderedRiskSum::default();
    let mut pcm_addon = OrderedRiskSum::default();

    for (&pc, rt_map) in &prepared.by_pc {
        let ir = CrifSimmRiskClassBreakdown::from_components(
            compute_ir_delta(rt_map, params, prepared.usd_to_calc)?,
            compute_ir_vega(rt_map, params, prepared.usd_to_calc)?,
            compute_ir_curvature(rt_map, params, side)?,
            T::zero(),
        );
        let eval = |d, v, bc| eval_non_ir_rc(d, v, bc, rt_map, prepared, params, side);
        let credit_qualifying = eval(CrifRiskType::CreditQ, CrifRiskType::CreditVol, true)?;
        let credit_non_qualifying =
            eval(CrifRiskType::CreditNonQ, CrifRiskType::CreditVolNonQ, false)?;
        let equity = eval(CrifRiskType::Equity, CrifRiskType::EquityVol, false)?;
        let commodity = eval(CrifRiskType::Commodity, CrifRiskType::CommodityVol, false)?;
        let fx = eval(CrifRiskType::FX, CrifRiskType::FXVol, false)?;

        let class_totals = [
            ir.total,
            credit_qualifying.total,
            credit_non_qualifying.total,
            equity.total,
            commodity.total,
            fx.total,
        ];
        let mut active = class_totals
            .iter()
            .copied()
            .filter(|x| x.val() != 0. || x.has_nonzero_derivative_lanes());
        let base_margin = if let Some(only) = active.next()
            && only.val() != 0.
            && active.next().is_none()
        {
            abs_ad(only)
        } else {
            simm_norm(
                6,
                |i| (class_totals[i], class_totals[i]),
                |i, j, a, b| Ok(T::from_f64(2. * params.psi[i][j]) * a * b),
            )?
        };
        let multiplier = prepared
            .pc_multipliers
            .get(&pc)
            .copied()
            .unwrap_or_else(T::one);
        let scaled_margin = base_margin * multiplier;

        simm_base_total.add(base_margin);
        pcm_addon.add((multiplier - T::one()) * base_margin);

        product_classes.insert(
            pc,
            CrifSimmProductClassReport {
                product_class: pc,
                interest_rate: ir,
                credit_qualifying,
                credit_non_qualifying,
                equity,
                commodity,
                fx,
                base_margin,
                multiplier,
                scaled_margin,
            },
        );
    }

    // Per ISDA SIMM / ORE `simmcalculator.cpp`, CRIF `AddOnNotionalFactor` is specified
    // in percentage points (e.g. `2.0` -> 2%), so the add-on is `|Notional| * (factor / 100.0)`.
    let mut notional_factor_addon = OrderedRiskSum::default();
    for (qual, &factor) in &prepared.notional_factors {
        if let Some(&notional) = prepared.notionals.get(qual) {
            let pct = T::from_f64(0.01);
            notional_factor_addon.add(if (notional.val() * factor.val()).is_finite() {
                notional * factor * pct
            } else {
                notional * (factor * pct)
            });
        }
    }

    // A multiplier below one offsets part or all of a product class. Sum
    // charges directly to retain smaller classes and their sensitivities.
    let simm_base_total = simm_base_total.uncompensated_value();
    let pcm_addon = pcm_addon.uncompensated_value();
    let notional_factor_addon = notional_factor_addon.uncompensated_value();
    let scaled_total = if product_classes.values().any(|pc| pc.multiplier.val() < 1.) {
        net_sensitivities(product_classes.values().map(|pc| pc.scaled_margin))
    } else {
        simm_base_total + pcm_addon
    };
    let total_im =
        net_sensitivities([scaled_total, notional_factor_addon, prepared.fixed_addon].into_iter());
    if !total_im.all_lanes_finite()
        || !simm_base_total.all_lanes_finite()
        || !pcm_addon.all_lanes_finite()
    {
        return Err(CrifSimmError::NonFiniteInput(
            "SIMM total initial margin".to_string(),
        ));
    }

    Ok(CrifSimmSideReport {
        side,
        product_classes,
        simm_base_total,
        product_class_multiplier_addon: pcm_addon,
        notional_factor_addon,
        fixed_addon: prepared.fixed_addon,
        total_im,
    })
}

/// Evaluates ISDA SIMM (`v2.6`, `v2.7`, or `v2.8`) for one legal netting set on both
/// `Call` (Collect) and `Post` sides in `calc_ccy`.
///
/// - `fx_to_calc_ccy` maps ISO currency codes to spot rates converting 1 unit of that
///   currency into `calc_ccy` (and must include `"USD"` whenever `calc_ccy != "USD"` and
///   sensitivity records are present, so USD concentration thresholds convert accurately).
/// - `AddOnNotionalFactor` follows ISDA CRIF / ORE `simmcalculator.cpp` percentage-point
///   convention (`|Notional| * factor / 100.0`).
/// - Wrapped in `ql_ad::TapeScope::rollback_on_err` to keep active `ArenaTape` length
///   invariant on error paths.
pub fn try_evaluate_crif_simm_portfolio<T: Real>(
    records: &[CrifRecord<T>],
    version: SimmVersion,
    calc_ccy: &str,
    fx_to_calc_ccy: &BTreeMap<String, T>,
) -> Result<CrifSimmPortfolioReport<T>, CrifSimmError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let prepared = prepare_crif(records, calc_ccy, fx_to_calc_ccy)?;
        let call = evaluate_prepared_side(&prepared, version, SimmSide::Call)?;
        let post = evaluate_prepared_side(&prepared, version, SimmSide::Post)?;
        let total_im = call.total_im;
        Ok(CrifSimmPortfolioReport {
            version,
            calc_ccy: prepared.calc_ccy,
            call,
            post,
            total_im,
        })
    })
}

/// Evaluates a single ISDA SIMM margin side (`Call` or `Post`) for one legal netting set.
pub fn try_evaluate_crif_simm_side<T: Real>(
    records: &[CrifRecord<T>],
    version: SimmVersion,
    side: SimmSide,
    calc_ccy: &str,
    fx_to_calc_ccy: &BTreeMap<String, T>,
) -> Result<CrifSimmSideReport<T>, CrifSimmError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let prepared = prepare_crif(records, calc_ccy, fx_to_calc_ccy)?;
        evaluate_prepared_side(&prepared, version, side)
    })
}

// ---------------------------------------------------------------------------
// BCBS-IOSCO Regulatory IM Schedule Calculator (`imschedulecalculator.cpp`)
// ---------------------------------------------------------------------------

/// Regulatory asset class for the BCBS-IOSCO standardized IM Schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImScheduleAssetClass {
    Rates,
    Credit,
    Fx,
    Equity,
    Commodity,
    Other,
}

impl ImScheduleAssetClass {
    /// Returns the BCBS-IOSCO supervisory gross initial-margin factor for `maturity_years`.
    /// As in ORE, rates and credit use the higher band at exactly 2 and 5 years.
    pub fn supervisory_rate(self, maturity_years: f64) -> f64 {
        match self {
            Self::Rates if maturity_years < 2.0 => 0.01,
            Self::Rates if maturity_years < 5.0 => 0.02,
            Self::Rates => 0.04,
            Self::Credit if maturity_years < 2.0 => 0.02,
            Self::Credit if maturity_years < 5.0 => 0.05,
            Self::Credit => 0.10,
            Self::Fx => 0.06,
            Self::Equity | Self::Commodity | Self::Other => 0.15,
        }
    }
}

/// Trade input row for [`try_evaluate_im_schedule`], denominated in the calculation currency.
#[derive(Clone, Debug, PartialEq)]
pub struct ImScheduleTrade<T: Real = f64> {
    pub trade_id: String,
    pub asset_class: ImScheduleAssetClass,
    pub notional: T,
    pub present_value: T,
    pub maturity_years: f64,
}

/// Side-specific (`Call` or `Post`) IM Schedule result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImScheduleSideReport<T: Real = f64> {
    pub side: SimmSide,
    pub gross_margin: T,
    pub gross_replacement_cost: T,
    pub net_replacement_cost: T,
    pub ngr: T,
    pub schedule_im: T,
}

/// Complete BCBS-IOSCO IM Schedule report across both `Call` (Collect) and `Post` sides.
#[derive(Clone, Debug, PartialEq)]
pub struct ImScheduleReport<T: Real = f64> {
    pub gross_margin: T,
    pub asset_class_gross_margins: BTreeMap<ImScheduleAssetClass, T>,
    pub call: ImScheduleSideReport<T>,
    pub post: ImScheduleSideReport<T>,
    /// Convenience alias for `call.gross_replacement_cost`.
    pub gross_replacement_cost: T,
    /// Convenience alias for `call.net_replacement_cost`.
    pub net_replacement_cost: T,
    /// Convenience alias for `call.ngr`.
    pub ngr: T,
    /// Convenience alias for `call.schedule_im`.
    pub schedule_im: T,
}

/// Collect/Post comparison summary between ISDA SIMM and BCBS-IOSCO IM Schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimmVsScheduleComparison<T: Real = f64> {
    pub call_simm_im: T,
    pub call_schedule_im: T,
    pub call_simm_minus_schedule: T,
    pub call_simm_is_lower: bool,
    pub post_simm_im: T,
    pub post_schedule_im: T,
    pub post_simm_minus_schedule: T,
    pub post_simm_is_lower: bool,
}

fn evaluate_schedule_side<T: Real>(
    trades: &[ImScheduleTrade<T>],
    gross_margin: T,
    side: SimmSide,
) -> ImScheduleSideReport<T> {
    let mut grc = OrderedRiskSum::default();
    let mut net_pv = OrderedRiskSum::default();
    for tr in trades {
        let signed_pv = match side {
            SimmSide::Call => tr.present_value,
            SimmSide::Post => -tr.present_value,
        };
        if signed_pv.val() > 0.0 {
            grc.add(signed_pv);
        }
        net_pv.add(signed_pv);
    }
    let grc = grc.value();
    let net_pv = net_pv.value();
    let nrc = if net_pv.val() > 0.0 {
        net_pv
    } else {
        T::zero()
    };
    let ngr = if grc.val() > 0.0 {
        let ratio = nrc / grc;
        if ratio.val() < 0.0 {
            T::zero()
        } else if ratio.val() > 1.0 {
            T::one()
        } else {
            ratio
        }
    } else {
        T::one()
    };
    let schedule_im = gross_margin * (T::from_f64(0.4) + T::from_f64(0.6) * ngr);
    ImScheduleSideReport {
        side,
        gross_margin,
        gross_replacement_cost: grc,
        net_replacement_cost: nrc,
        ngr,
        schedule_im,
    }
}

/// Evaluates the BCBS-IOSCO standardized IM Schedule for a netting set of trades:
/// $$\mathrm{IM}_{\text{sched}} = \mathrm{GrossMargin} \cdot (0.4 + 0.6\,\mathrm{NGR}),$$
/// where $\mathrm{NGR} = \mathrm{NRC} / \mathrm{GRC}$ clamped to $[0, 1]$ and
/// $\mathrm{NGR} = 1$ when $\mathrm{GRC} = 0$. This is the general ORE
/// convention. No jurisdiction-specific zero-GRC override is applied.
pub fn try_evaluate_im_schedule<T: Real>(
    trades: &[ImScheduleTrade<T>],
) -> Result<ImScheduleReport<T>, CrifSimmError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let mut gross_margin = OrderedRiskSum::default();
        let mut asset_class_gross_margins: BTreeMap<_, OrderedRiskSum<T>> = BTreeMap::new();

        for tr in trades {
            let invalid = |msg: &str| {
                CrifSimmError::InvalidScheduleTrade(format!("trade '{}' {msg}", tr.trade_id))
            };
            if !tr.notional.all_lanes_finite() || tr.notional.val() < 0.0 {
                return Err(invalid("notional must be finite and non-negative"));
            }
            if !tr.present_value.all_lanes_finite() {
                return Err(invalid("present_value must be finite"));
            }
            if !tr.maturity_years.is_finite() || tr.maturity_years < 0.0 {
                return Err(invalid("maturity_years must be finite and non-negative"));
            }
            let gm = tr.notional * T::from_f64(tr.asset_class.supervisory_rate(tr.maturity_years));
            gross_margin.add(gm);
            asset_class_gross_margins
                .entry(tr.asset_class)
                .or_default()
                .add(gm);
        }

        let gross_margin = gross_margin.uncompensated_value();
        let call = evaluate_schedule_side(trades, gross_margin, SimmSide::Call);
        let post = evaluate_schedule_side(trades, gross_margin, SimmSide::Post);
        if [call, post].iter().any(|side| {
            ![
                side.gross_margin,
                side.gross_replacement_cost,
                side.net_replacement_cost,
                side.ngr,
                side.schedule_im,
            ]
            .iter()
            .all(Real::all_lanes_finite)
        }) {
            return Err(CrifSimmError::NonFiniteInput(
                "IM schedule output".to_string(),
            ));
        }

        Ok(ImScheduleReport {
            gross_margin,
            asset_class_gross_margins: charge_totals(asset_class_gross_margins)?,
            gross_replacement_cost: call.gross_replacement_cost,
            net_replacement_cost: call.net_replacement_cost,
            ngr: call.ngr,
            schedule_im: call.schedule_im,
            call,
            post,
        })
    })
}

/// Compares Collect (`Call`) and `Post` initial margins between ISDA SIMM and IM Schedule.
pub fn compare_simm_and_schedule<T: Real>(
    simm: &CrifSimmPortfolioReport<T>,
    schedule: &ImScheduleReport<T>,
) -> SimmVsScheduleComparison<T> {
    let call_diff = simm.call.total_im - schedule.call.schedule_im;
    let post_diff = simm.post.total_im - schedule.post.schedule_im;
    SimmVsScheduleComparison {
        call_simm_im: simm.call.total_im,
        call_schedule_im: schedule.call.schedule_im,
        call_simm_minus_schedule: call_diff,
        call_simm_is_lower: call_diff.val() < 0.0,
        post_simm_im: simm.post.total_im,
        post_schedule_im: schedule.post.schedule_im,
        post_simm_minus_schedule: post_diff,
        post_simm_is_lower: post_diff.val() < 0.0,
    }
}
