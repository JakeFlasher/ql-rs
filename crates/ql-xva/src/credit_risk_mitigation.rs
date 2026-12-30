//! Basel CRE22 credit-risk mitigation calculations.
//!
//! This compact service covers one collateral or guarantee leg at a time.  It
//! implements the simple collateral approach, the comprehensive supervisory
//! haircut approach, and proportional guarantee substitution.  Legal,
//! eligibility and documentation requirements remain caller responsibilities;
//! the numerical treatment is intentionally explicit in the input.

use ql_ad::{Real, ScaledJetCoeff};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrmMethod {
    SimpleCollateral,
    ComprehensiveCollateral,
    Guarantee,
}

/// One banking-book exposure and a single CRE22 protection leg.
#[derive(Clone, Debug, PartialEq)]
pub struct CreditRiskMitigationSpec<T: Real = f64> {
    pub method: CrmMethod,
    pub exposure_amount: T,
    pub exposure_risk_weight: T,
    pub collateral_amount: T,
    pub collateral_risk_weight: T,
    pub guarantee_amount: T,
    pub guarantor_risk_weight: T,
    /// Comprehensive-approach haircut on the exposure.
    pub exposure_haircut: T,
    /// Supervisory haircut on collateral or guarantee value.
    pub protection_haircut: T,
    /// Additional haircut for a currency mismatch.
    pub currency_mismatch_haircut: T,
    pub exposure_maturity_years: T,
    pub protection_maturity_years: T,
    pub original_protection_maturity_years: T,
    /// CRE22 simple-approach floor; 20% unless a qualifying zero-risk-weight
    /// cash or sovereign exception is explicitly selected.
    pub simple_risk_weight_floor: T,
    pub allow_zero_simple_floor: bool,
    pub capital_ratio: T,
}

impl<T: Real> Default for CreditRiskMitigationSpec<T> {
    fn default() -> Self {
        Self {
            method: CrmMethod::ComprehensiveCollateral,
            exposure_amount: T::zero(),
            exposure_risk_weight: T::zero(),
            collateral_amount: T::zero(),
            collateral_risk_weight: T::zero(),
            guarantee_amount: T::zero(),
            guarantor_risk_weight: T::zero(),
            exposure_haircut: T::zero(),
            protection_haircut: T::zero(),
            currency_mismatch_haircut: T::zero(),
            exposure_maturity_years: T::one(),
            protection_maturity_years: T::one(),
            original_protection_maturity_years: T::one(),
            simple_risk_weight_floor: T::from_f64(0.20),
            allow_zero_simple_floor: false,
            capital_ratio: T::from_f64(0.08),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CreditRiskMitigationReport<T: Real = f64> {
    pub unadjusted_exposure: T,
    pub post_crm_exposure: T,
    pub protected_amount: T,
    pub unsecured_amount: T,
    pub maturity_adjustment: T,
    pub protected_risk_weight: T,
    pub risk_weighted_assets: T,
    pub capital_requirement: T,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CreditRiskMitigationError {
    #[error("CRM input must be finite and non-negative: {0}")]
    InvalidInput(&'static str),
    #[error("CRM haircut must lie in [0, 1]: {0}")]
    InvalidHaircut(&'static str),
    #[error(
        "maturities must be finite and positive, and residual protection cannot exceed its original term"
    )]
    InvalidMaturity,
    #[error("financial collateral maturity mismatch is not allowed under the simple approach")]
    SimpleMaturityMismatch,
    #[error(
        "maturity mismatch requires original maturity >= 1 year and residual maturity >= 3 months"
    )]
    MaturityMismatchNotEligible,
    #[error("the selected CRM method requires a positive protection amount")]
    MissingProtection,
    #[error("CRM result is non-finite")]
    NonFiniteResult,
}

fn amount<T: Real>(value: T, name: &'static str) -> Result<(), CreditRiskMitigationError> {
    if !value.all_lanes_finite() || value.val() < 0.0 {
        Err(CreditRiskMitigationError::InvalidInput(name))
    } else {
        Ok(())
    }
}

fn haircut<T: Real>(value: T, name: &'static str) -> Result<(), CreditRiskMitigationError> {
    amount(value, name)?;
    if value.val() > 1.0 {
        Err(CreditRiskMitigationError::InvalidHaircut(name))
    } else {
        Ok(())
    }
}

fn maturity_adjustment<T: Real>(
    s: &CreditRiskMitigationSpec<T>,
) -> Result<T, CreditRiskMitigationError> {
    if s.protection_maturity_years.val() >= s.exposure_maturity_years.val() {
        return Ok(T::one());
    }
    if s.original_protection_maturity_years.val() < 1.0 || s.protection_maturity_years.val() < 0.25
    {
        return Err(CreditRiskMitigationError::MaturityMismatchNotEligible);
    }
    let t = s.protection_maturity_years.min_val(T::from_f64(5.0));
    let denominator = s.exposure_maturity_years.min_val(T::from_f64(5.0)) - 0.25;
    Ok((t - 0.25) / denominator)
}

// CRE22.46 and .82. Compute both balances from the monetary legs. For
// matched notionals a small haircut may be the entire unsecured exposure.
fn haircut_balances<T: Real>(
    s: &CreditRiskMitigationSpec<T>,
    protection: T,
    adjustment: T,
) -> (T, T) {
    let exposure = s.exposure_amount;
    if 1. - s.protection_haircut.val() < s.currency_mismatch_haircut.val() {
        return (T::zero(), exposure);
    }
    let amount = protection * adjustment;
    let haircut = amount * s.protection_haircut;
    let currency = amount * s.currency_mismatch_haircut;
    let add_on = if s.method == CrmMethod::ComprehensiveCollateral {
        exposure * s.exposure_haircut
    } else {
        T::zero()
    };
    let one = ScaledJetCoeff::from_f64(1.);
    let residual = |base: T| {
        T::sum_products(&[
            (one, [base]),
            (-one, [amount]),
            (one, [haircut]),
            (one, [currency]),
            (one, [add_on]),
        ])
    };
    let covered = -residual(T::zero());
    if covered.val() < 0. {
        return (T::zero(), exposure);
    }
    let uncovered = residual(exposure);
    // Guarantee substitution keeps the exposure at an exact full-cover tie.
    if uncovered.val() < 0. || (uncovered.val() == 0. && s.method == CrmMethod::Guarantee) {
        (exposure, T::zero())
    } else {
        (covered, uncovered)
    }
}

/// Evaluate CRE22 simple/comprehensive collateral or guarantee substitution.
/// CRE22.3 limits the charge to the unmitigated transaction. An adverse
/// substitution reports zero recognised protection. Ties keep the CRM branch.
pub fn try_evaluate_credit_risk_mitigation<T: Real>(
    s: &CreditRiskMitigationSpec<T>,
) -> Result<CreditRiskMitigationReport<T>, CreditRiskMitigationError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        amount(s.exposure_amount, "exposure_amount")?;
        amount(s.exposure_risk_weight, "exposure_risk_weight")?;
        amount(s.collateral_amount, "collateral_amount")?;
        amount(s.collateral_risk_weight, "collateral_risk_weight")?;
        amount(s.guarantee_amount, "guarantee_amount")?;
        amount(s.guarantor_risk_weight, "guarantor_risk_weight")?;
        amount(s.simple_risk_weight_floor, "simple_risk_weight_floor")?;
        amount(s.capital_ratio, "capital_ratio")?;
        for (value, name) in [
            (s.exposure_haircut, "exposure_haircut"),
            (s.protection_haircut, "protection_haircut"),
            (s.currency_mismatch_haircut, "currency_mismatch_haircut"),
        ] {
            haircut(value, name)?;
        }
        // Validate maturity domains before applying method-specific mismatch rules
        // so malformed inputs produce the same typed error for every method.
        if [
            s.exposure_maturity_years,
            s.protection_maturity_years,
            s.original_protection_maturity_years,
        ]
        .iter()
        .any(|m| !m.all_lanes_finite() || m.val() <= 0.)
            || s.protection_maturity_years.val() > s.original_protection_maturity_years.val()
        {
            return Err(CreditRiskMitigationError::InvalidMaturity);
        }
        if matches!(s.method, CrmMethod::SimpleCollateral)
            && s.protection_maturity_years.val() < s.exposure_maturity_years.val()
        {
            return Err(CreditRiskMitigationError::SimpleMaturityMismatch);
        }
        let protection = match s.method {
            CrmMethod::SimpleCollateral | CrmMethod::ComprehensiveCollateral => s.collateral_amount,
            CrmMethod::Guarantee => s.guarantee_amount,
        };
        if protection.val() <= 0.0 && s.exposure_amount.val() > 0.0 {
            return Err(CreditRiskMitigationError::MissingProtection);
        }
        let adjustment = maturity_adjustment(s)?;
        let exposure = s.exposure_amount;
        let weight = match s.method {
            CrmMethod::SimpleCollateral => {
                let floor = if s.allow_zero_simple_floor {
                    T::zero()
                } else {
                    s.simple_risk_weight_floor
                };
                s.collateral_risk_weight.max_val(floor)
            }
            CrmMethod::ComprehensiveCollateral => s.exposure_risk_weight,
            CrmMethod::Guarantee => s.guarantor_risk_weight,
        };
        let (protected, unsecured, protected_rw) = if weight.val() > s.exposure_risk_weight.val() {
            (T::zero(), exposure, s.exposure_risk_weight)
        } else if s.method == CrmMethod::SimpleCollateral {
            let covered = exposure.min_val(protection);
            (covered, exposure - covered, weight)
        } else {
            let (covered, uncovered) = haircut_balances(s, protection, adjustment);
            (covered, uncovered, weight)
        };
        let unsecured_rwa = unsecured * s.exposure_risk_weight;
        let (post_crm, rwa) = match s.method {
            CrmMethod::SimpleCollateral | CrmMethod::Guarantee => {
                (exposure, protected * protected_rw + unsecured_rwa)
            }
            CrmMethod::ComprehensiveCollateral => (unsecured, unsecured_rwa),
        };
        let report = CreditRiskMitigationReport {
            unadjusted_exposure: s.exposure_amount,
            post_crm_exposure: post_crm,
            protected_amount: protected,
            unsecured_amount: unsecured,
            maturity_adjustment: adjustment,
            protected_risk_weight: protected_rw,
            risk_weighted_assets: rwa,
            capital_requirement: rwa * s.capital_ratio,
        };
        if [
            report.unadjusted_exposure,
            report.post_crm_exposure,
            report.protected_amount,
            report.unsecured_amount,
            report.maturity_adjustment,
            report.protected_risk_weight,
            report.risk_weighted_assets,
            report.capital_requirement,
        ]
        .iter()
        .any(|value| !value.all_lanes_finite())
        {
            return Err(CreditRiskMitigationError::NonFiniteResult);
        }
        Ok(report)
    })
}

pub fn evaluate_credit_risk_mitigation<T: Real>(
    s: &CreditRiskMitigationSpec<T>,
) -> CreditRiskMitigationReport<T> {
    try_evaluate_credit_risk_mitigation(s).unwrap_or(CreditRiskMitigationReport {
        unadjusted_exposure: T::zero(),
        post_crm_exposure: T::zero(),
        protected_amount: T::zero(),
        unsecured_amount: T::zero(),
        maturity_adjustment: T::zero(),
        protected_risk_weight: T::zero(),
        risk_weighted_assets: T::zero(),
        capital_requirement: T::zero(),
    })
}
