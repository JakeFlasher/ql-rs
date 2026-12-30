//! Basel CRE20 standardised credit-risk weights for individual exposures.
//!
//! The module is deliberately a compact calculation service: it maps the
//! principal exposure classes and rating buckets in CRE20 to risk weights,
//! applies a transparent financial-collateral proxy, and aggregates RWA and
//! the 8% Pillar-1 capital charge.  Jurisdictional choices (eg SCRA grade or
//! residential real-estate cash-flow dependence) are represented explicitly
//! in the input rather than hidden in a global configuration.

use ql_ad::Real;
use thiserror::Error;

/// External-rating buckets used in CRE20 Tables 1, 6 and 10.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditRating {
    AaaToAa,
    A,
    Bbb,
    /// BB+ through B− for sovereigns and banks, BB+ through BB− for corporates.
    Bb,
    /// Below B− for sovereigns and banks, below BB− for corporates.
    BelowBb,
    /// Also used when external ratings are inapplicable under the chosen SCRA regime.
    Unrated,
}

/// Standardised credit-risk assessment grades for unrated bank exposures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BankGrade {
    A,
    B,
    C,
}

/// Principal CRE20 exposure classes represented by this service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreditExposureClass {
    Sovereign,
    Bank,
    Corporate,
    ResidentialMortgage,
    RegulatoryRetail,
    Equity,
    OtherAsset,
}

/// Other-asset treatments from CRE20.110.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtherAssetKind {
    General,
    Cash,
    CollectionItem,
}

/// A single exposure in reporting-currency units.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditExposure<T: Real = f64> {
    pub class: CreditExposureClass,
    pub amount: T,
    pub rating: CreditRating,
    /// Used for bank SCRA exposures only when `rating` is `Unrated`.
    pub bank_grade: Option<BankGrade>,
    /// CRE20.19/20.31 short-term bank treatment (three months or less).
    pub short_term: bool,
    /// Residential-mortgage property value. Required for that class.
    pub property_value: Option<T>,
    /// CRE20.84 cash-flow-dependent residential real estate flag.
    pub cash_flow_dependent: bool,
    /// CRE20.66 transactor flag (45% versus 75% regulatory retail).
    pub retail_transactor: bool,
    /// CRE20.57 400% treatment for speculative unlisted equity.
    pub speculative_unlisted_equity: bool,
    /// CRE20.59 national-programme equity concession (100%).
    pub national_programme_equity: bool,
    pub other_asset_kind: OtherAssetKind,
    /// Specific provisions and partial write-offs reduce the risk-weighted
    /// exposure before CRM, as required by CRE20.1.
    pub specific_provisions: T,
    /// Eligible financial collateral amount under the simple CRM proxy.
    pub collateral: T,
    /// Haircut applied to collateral value (eg 0 for cash, 0.15 for a 15%
    /// supervisory haircut).  The mitigated exposure remains at the original
    /// risk weight; collateral substitution is outside this compact API.
    pub collateral_haircut: T,
}

impl<T: Real> CreditExposure<T> {
    pub fn new(class: CreditExposureClass, amount: T) -> Self {
        Self {
            class,
            amount,
            rating: CreditRating::Unrated,
            bank_grade: None,
            short_term: false,
            property_value: None,
            cash_flow_dependent: false,
            retail_transactor: false,
            speculative_unlisted_equity: false,
            national_programme_equity: false,
            other_asset_kind: OtherAssetKind::General,
            specific_provisions: T::zero(),
            collateral: T::zero(),
            collateral_haircut: T::zero(),
        }
    }
}

/// Aggregate calculation specification.
#[derive(Clone, Debug, PartialEq)]
pub struct StandardizedCreditRiskSpec<T: Real = f64> {
    pub exposures: Vec<CreditExposure<T>>,
    pub capital_ratio: T,
}

impl<T: Real> StandardizedCreditRiskSpec<T> {
    pub fn basel(exposures: Vec<CreditExposure<T>>) -> Self {
        Self {
            exposures,
            capital_ratio: T::from_f64(0.08),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreditExposureReport<T: Real = f64> {
    pub class: CreditExposureClass,
    pub risk_weight: T,
    pub gross_exposure: T,
    pub provision_adjusted_exposure: T,
    pub collateral_adjusted_exposure: T,
    pub risk_weighted_assets: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StandardizedCreditRiskReport<T: Real = f64> {
    pub exposures: Vec<CreditExposureReport<T>>,
    pub total_exposure: T,
    pub total_risk_weighted_assets: T,
    pub capital_requirement: T,
    pub capital_ratio: T,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum StandardizedCreditRiskError {
    #[error("credit input must be finite and non-negative: {0}")]
    InvalidInput(&'static str),
    #[error("residential-mortgage property value is required and positive")]
    InvalidPropertyValue,
    #[error("bank exposure needs either an external rating or an SCRA grade")]
    MissingBankAssessment,
    #[error("capital ratio must be finite and non-negative")]
    InvalidCapitalRatio,
    #[error("standardised credit-risk result is non-finite")]
    NonFiniteResult,
}

fn rating_weight(rating: CreditRating, weights: [f64; 6]) -> f64 {
    match rating {
        CreditRating::AaaToAa => weights[0],
        CreditRating::A => weights[1],
        CreditRating::Bbb => weights[2],
        CreditRating::Bb => weights[3],
        CreditRating::BelowBb => weights[4],
        CreditRating::Unrated => weights[5],
    }
}

fn validate_amount<T: Real>(x: T, name: &'static str) -> Result<(), StandardizedCreditRiskError> {
    if !x.all_lanes_finite() || x.val() < 0.0 {
        Err(StandardizedCreditRiskError::InvalidInput(name))
    } else {
        Ok(())
    }
}

fn base_risk_weight<T: Real>(e: &CreditExposure<T>) -> Result<T, StandardizedCreditRiskError> {
    let w = match e.class {
        CreditExposureClass::Sovereign => {
            rating_weight(e.rating, [0.0, 0.20, 0.50, 1.0, 1.50, 1.0])
        }
        CreditExposureClass::Bank => {
            if e.rating == CreditRating::Unrated {
                let grade = e
                    .bank_grade
                    .ok_or(StandardizedCreditRiskError::MissingBankAssessment)?;
                let weights = if e.short_term {
                    [0.20, 0.50, 1.50]
                } else {
                    [0.40, 0.75, 1.50]
                };
                weights[grade as usize]
            } else {
                let weights = if e.short_term {
                    [0.20, 0.20, 0.20, 0.50, 1.50, 1.50]
                } else {
                    [0.20, 0.30, 0.50, 1.0, 1.50, 1.50]
                };
                rating_weight(e.rating, weights)
            }
        }
        CreditExposureClass::Corporate => {
            rating_weight(e.rating, [0.20, 0.50, 0.75, 1.0, 1.50, 1.0])
        }
        CreditExposureClass::ResidentialMortgage => {
            let property = e
                .property_value
                .ok_or(StandardizedCreditRiskError::InvalidPropertyValue)?;
            if !property.all_lanes_finite() || property.val() <= 0.0 {
                return Err(StandardizedCreditRiskError::InvalidPropertyValue);
            }
            let ltv = e.amount.val() / property.val();
            let buckets = if e.cash_flow_dependent {
                [
                    (0.50, 0.30),
                    (0.60, 0.35),
                    (0.80, 0.45),
                    (0.90, 0.60),
                    (1.0, 0.75),
                ]
            } else {
                [
                    (0.50, 0.20),
                    (0.60, 0.25),
                    (0.80, 0.30),
                    (0.90, 0.40),
                    (1.0, 0.50),
                ]
            };
            buckets
                .iter()
                .find(|(limit, _)| ltv <= *limit)
                .map(|(_, weight)| *weight)
                .unwrap_or(if e.cash_flow_dependent { 1.05 } else { 0.70 })
        }
        CreditExposureClass::RegulatoryRetail => {
            if e.retail_transactor {
                0.45
            } else {
                0.75
            }
        }
        CreditExposureClass::Equity => {
            if e.national_programme_equity {
                1.0
            } else if e.speculative_unlisted_equity {
                4.0
            } else {
                2.5
            }
        }
        CreditExposureClass::OtherAsset => match e.other_asset_kind {
            OtherAssetKind::General => 1.0,
            OtherAssetKind::Cash => 0.0,
            OtherAssetKind::CollectionItem => 0.20,
        },
    };
    Ok(T::from_f64(w))
}

/// Evaluate CRE20 risk weights and aggregate standardised credit-risk RWA.
pub fn try_evaluate_standardized_credit_risk<T: Real>(
    spec: &StandardizedCreditRiskSpec<T>,
) -> Result<StandardizedCreditRiskReport<T>, StandardizedCreditRiskError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !spec.capital_ratio.all_lanes_finite() || spec.capital_ratio.val() < 0.0 {
            return Err(StandardizedCreditRiskError::InvalidCapitalRatio);
        }
        let mut reports = Vec::with_capacity(spec.exposures.len());
        let mut total = T::zero();
        let mut rwa = T::zero();
        for e in &spec.exposures {
            validate_amount(e.amount, "amount")?;
            validate_amount(e.specific_provisions, "specific_provisions")?;
            validate_amount(e.collateral, "collateral")?;
            if !e.collateral_haircut.all_lanes_finite()
                || !(0.0..=1.0).contains(&e.collateral_haircut.val())
            {
                return Err(StandardizedCreditRiskError::InvalidInput(
                    "collateral_haircut",
                ));
            }
            if e.specific_provisions.val() > e.amount.val() {
                return Err(StandardizedCreditRiskError::InvalidInput(
                    "specific_provisions",
                ));
            }
            let weight = base_risk_weight(e)?;
            let provision_adjusted = (e.amount - e.specific_provisions).max_val(T::zero());
            let collateral_value = e.collateral * (T::one() - e.collateral_haircut);
            let adjusted = (provision_adjusted - collateral_value).max_val(T::zero());
            let exposure_rwa = adjusted * weight;
            total += provision_adjusted;
            rwa += exposure_rwa;
            reports.push(CreditExposureReport {
                class: e.class,
                risk_weight: weight,
                gross_exposure: e.amount,
                provision_adjusted_exposure: provision_adjusted,
                collateral_adjusted_exposure: adjusted,
                risk_weighted_assets: exposure_rwa,
            });
        }
        let capital = rwa * spec.capital_ratio;
        if [total, rwa, capital].iter().any(|x| !x.all_lanes_finite()) {
            return Err(StandardizedCreditRiskError::NonFiniteResult);
        }
        Ok(StandardizedCreditRiskReport {
            exposures: reports,
            total_exposure: total,
            total_risk_weighted_assets: rwa,
            capital_requirement: capital,
            capital_ratio: spec.capital_ratio,
        })
    })
}

/// Infallible convenience wrapper retaining the crate's historical style.
pub fn evaluate_standardized_credit_risk<T: Real>(
    spec: &StandardizedCreditRiskSpec<T>,
) -> StandardizedCreditRiskReport<T> {
    try_evaluate_standardized_credit_risk(spec).unwrap_or(StandardizedCreditRiskReport {
        exposures: Vec::new(),
        total_exposure: T::zero(),
        total_risk_weighted_assets: T::zero(),
        capital_requirement: T::zero(),
        capital_ratio: spec.capital_ratio,
    })
}
