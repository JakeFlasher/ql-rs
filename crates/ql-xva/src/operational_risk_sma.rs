//! Basel OPE25 Standardised Measurement Approach (SMA) for operational risk.
//!
//! The implementation follows the Basel marginal Business Indicator Component
//! (BIC) buckets and the Internal Loss Multiplier (ILM).  Amounts are expressed
//! in one consistent reporting currency (the standard's examples use euros).
//! Banks in bucket 1 (BI <= 1bn) use ILM = 1 under the Basel treatment; the
//! loss history is retained in the input for auditability but does not change
//! capital unless a jurisdiction exercises its national discretion.

use ql_ad::Real;
use thiserror::Error;

const BUCKET_1: f64 = 1.0e9;
const BUCKET_2: f64 = 30.0e9;
const RWA_MULTIPLIER: f64 = 12.5;

/// Invalid input to [`try_evaluate_operational_risk_sma`].
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum OperationalRiskSmaError {
    #[error("business-indicator components must be finite and non-negative")]
    InvalidBusinessIndicator,
    #[error("at least five finite non-negative annual loss observations are required")]
    InvalidLossHistory,
    #[error("operational-risk result is non-finite")]
    NonFiniteResult,
}

/// Inputs for the Basel OPE25 Standardised Approach.
#[derive(Clone, Debug, PartialEq)]
pub struct OperationalRiskSmaSpec<T: Real = f64> {
    /// Interest, leases and dividend component (ILDC).
    pub interest_lease_dividend_component: T,
    /// Services component (SC).
    pub services_component: T,
    /// Financial component (FC).
    pub financial_component: T,
    /// Annual operational losses, net of recoveries.  Five observations are
    /// the minimum permitted during the initial phase-in; up to ten are used.
    pub annual_operational_losses: Vec<T>,
}

/// OPE25 SMA output, in the same currency units as the input components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperationalRiskSmaReport<T: Real = f64> {
    pub business_indicator: T,
    pub business_indicator_component: T,
    pub average_annual_operational_loss: T,
    pub loss_component: T,
    pub internal_loss_multiplier: T,
    pub operational_risk_capital: T,
    pub operational_risk_rwa: T,
    /// 1, 2, or 3 according to the BI thresholds.
    pub business_indicator_bucket: u8,
}

/// Evaluate the checked Basel OPE25 SMA.
pub fn try_evaluate_operational_risk_sma<T: Real>(
    spec: &OperationalRiskSmaSpec<T>,
) -> Result<OperationalRiskSmaReport<T>, OperationalRiskSmaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let components = [
            spec.interest_lease_dividend_component,
            spec.services_component,
            spec.financial_component,
        ];
        if components
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
        {
            return Err(OperationalRiskSmaError::InvalidBusinessIndicator);
        }
        if spec.annual_operational_losses.len() < 5
            || spec
                .annual_operational_losses
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
        {
            return Err(OperationalRiskSmaError::InvalidLossHistory);
        }

        let bi = components.iter().copied().fold(T::zero(), |sum, x| sum + x);
        if !bi.all_lanes_finite() || bi.val() < 0.0 {
            return Err(OperationalRiskSmaError::InvalidBusinessIndicator);
        }

        // OPE25 uses ten years once available; the initial phase-in permits five.
        // Taking the most recent observations makes the behavior deterministic for
        // callers that retain a longer loss history.
        let start = spec.annual_operational_losses.len().saturating_sub(10);
        let loss_window = &spec.annual_operational_losses[start..];
        let average_loss = loss_window
            .iter()
            .copied()
            .fold(T::zero(), |sum, x| sum + x)
            / loss_window.len() as f64;
        let lc = average_loss * 15.0;

        let (bucket, bic, ilm) = if bi.val() == 0.0 {
            (1, T::zero(), T::zero())
        } else if bi.val() <= BUCKET_1 {
            // Basel's bucket-1 treatment fixes ILM at one and does not use loss
            // history unless national discretion is explicitly enabled.
            (1, bi * 0.12, T::one())
        } else {
            let b1 = T::from_f64(BUCKET_1) * 0.12;
            let b2 = (bi.min_val(T::from_f64(BUCKET_2)) - BUCKET_1).max_val(T::zero()) * 0.15;
            let b3 = (bi - BUCKET_2).max_val(T::zero()) * 0.18;
            let bic = b1 + b2 + b3;
            // BCBS OPE25.8: ILM = ln(exp(1)-1 + (LC/BIC)^0.8).
            // Guard LC == 0 so constant zero losses stay smooth w.r.t. BI (ILM = ln(e - 1)),
            // while an active zero-loss tangent hits the genuine infinite-slope boundary of x^0.8.
            let ilm = if lc.val() == 0.0 {
                if lc.has_nonzero_derivative_lanes() {
                    return Err(OperationalRiskSmaError::NonFiniteResult);
                }
                T::from_f64((std::f64::consts::E - 1.0).ln())
            } else {
                let ratio = (lc / bic).max_val(T::zero());
                (T::from_f64(std::f64::consts::E - 1.0) + ratio.powf(0.8)).ln()
            };
            (if bi.val() <= BUCKET_2 { 2 } else { 3 }, bic, ilm)
        };

        let capital = bic * ilm;
        let rwa = capital * RWA_MULTIPLIER;
        let report = OperationalRiskSmaReport {
            business_indicator: bi,
            business_indicator_component: bic,
            average_annual_operational_loss: average_loss,
            loss_component: lc,
            internal_loss_multiplier: ilm,
            operational_risk_capital: capital,
            operational_risk_rwa: rwa,
            business_indicator_bucket: bucket,
        };
        if [
            report.business_indicator,
            report.business_indicator_component,
            report.average_annual_operational_loss,
            report.loss_component,
            report.internal_loss_multiplier,
            report.operational_risk_capital,
            report.operational_risk_rwa,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            Err(OperationalRiskSmaError::NonFiniteResult)
        } else {
            Ok(report)
        }
    })
}
