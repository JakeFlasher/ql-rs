//! Basel OPE25 Standardised Measurement Approach (SMA) for operational risk.
//!
//! The implementation follows the Basel marginal Business Indicator Component
//! (BIC) buckets and the Internal Loss Multiplier (ILM). Supply amounts in
//! whole euros or euro equivalents for the €1bn and €30bn thresholds.
//! The Basel default uses the BIC alone for bucket 1 and for fewer than five
//! years of losses. Supervisory overrides are outside this calculation.

use ql_ad::{Jet2Term, Real, ScaledJetCoeff};
use ql_math::sample_moments::OrderedRiskSum;
use thiserror::Error;

const RWA_MULTIPLIER: f64 = 12.5;

/// Invalid input to [`try_evaluate_operational_risk_sma`].
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum OperationalRiskSmaError {
    #[error("business-indicator components must be finite and non-negative")]
    InvalidBusinessIndicator,
    #[error("annual loss observations must be finite and non-negative")]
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
    /// Annual losses net of recoveries, oldest first. Supply up to ten recent
    /// qualifying years or a longer history from which the last ten are used.
    pub annual_operational_losses: Vec<T>,
}

/// OPE25 SMA output, in the same currency units as the input components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperationalRiskSmaReport<T: Real = f64> {
    pub business_indicator: T,
    pub business_indicator_component: T,
    /// Observed mean, or zero with no observations. The mean and its 15× loss
    /// component remain diagnostics when only the BIC enters capital.
    pub average_annual_operational_loss: T,
    pub loss_component: T,
    pub internal_loss_multiplier: T,
    pub operational_risk_capital: T,
    pub operational_risk_rwa: T,
    /// 1, 2, or 3 according to the BI thresholds.
    pub business_indicator_bucket: u8,
}

// The two additions can lose one ulp in total. Near either OPE25.7
// boundary, round once so both small components count toward the bucket.
pub(crate) fn business_indicator<T: Real>(components: [T; 3], billion: f64) -> T {
    let [a, b, c] = components;
    let value = a.val() + b.val() + c.val();
    if [billion, 30. * billion]
        .into_iter()
        .any(|x| (x.next_down()..=x.next_up()).contains(&value))
    {
        let one = ScaledJetCoeff::from_f64(1.);
        T::sum_products(&components.map(|x| (one, [x])))
    } else if components.iter().all(Real::has_nonzero_derivative_lanes) {
        let mut total = OrderedRiskSum::default();
        for component in components {
            total.add(component);
        }
        total.uncompensated_value()
    } else {
        a + b + c
    }
}

// OPE25.7. The checked D424 calculator takes billions and this service takes euros.
// The upper endpoint belongs to the lower bucket, including its marginal rate.
pub(crate) fn business_indicator_component<T: Real>(bi: T, billion: f64) -> (u8, T) {
    if bi.val() <= billion {
        return (1, bi * 0.12);
    }
    let b1 = billion * 0.12;
    let threshold = 30. * billion;
    if bi.val() <= threshold {
        (2, (bi - billion) * 0.15 + b1)
    } else {
        (3, (bi - threshold) * 0.18 + (b1 + 29. * billion * 0.15))
    }
}

/// OPE25.8 multiplier and capital for an eligible loss window.
pub(crate) fn loss_adjusted_capital<T: Real>(lc: T, bic: T) -> (T, T) {
    let base = std::f64::consts::E - 1.;
    let (x, y) = (lc.val(), bic.val());
    if x == 0. {
        let ilm = T::from_f64(base.ln());
        return (ilm, bic * ilm);
    }

    // The ratio may underflow while the two powers are still normal.
    let scaled = ScaledJetCoeff::from_f64;
    let ratio = x / y;
    let power = if ratio.is_normal() {
        let power = ratio.powf(0.8);
        if !T::needs_second_order() {
            let arg = power + base;
            let g = 0.8 * power / arg;
            let (fx, fy, kx) = (g / x, -g / y, g / ratio);
            if fx.is_normal() && fy.is_normal() && kx.is_normal() {
                let (dx, dy) = (lc - x, bic - y);
                let ilm = arg.ln();
                return (dx * fx + dy * fy + ilm, dx * kx + dy * (ilm - g) + y * ilm);
            }
        }
        scaled(power)
    } else {
        scaled(x.powf(0.8)) / y.powf(0.8)
    };
    let arg = power + scaled(base);
    let ilm = arg.to_f64().ln();

    // g and h are the first two derivatives of ILM with respect to log(x/y).
    // Form h directly to avoid subtracting nearly equal terms at high losses.
    let g = power / arg * 0.8;
    let h = g * (0.8 * base) / arg;
    let n = T::derivative_order();
    if n > 2 {
        // D = d/d log(x/y). Starting from Dg = g(0.8−g), use the product
        // rule to build the higher log derivatives without differencing g.
        let mut d = vec![scaled(ilm), g, h];
        for i in 3..=n {
            let mut next = d[i - 1] * (scaled(0.8) - g * 2.);
            let mut choose = 1.;
            for j in 1..i - 2 {
                choose *= (i - 1 - j) as f64 / j as f64;
                next = next - d[j + 1] * d[i - j - 1] * choose;
            }
            d.push(next);
        }
        // The next Taylor coefficients along x and y apply (D−i)/(i+1)x
        // and (−D−j)/(j+1)y. Keep these scaled until all seeds are present.
        let mut coeffs = Vec::new();
        for i in 0..=n {
            let mut row = d[..=n-i].to_vec();
            for j in 0..=n-i {
                coeffs.push((row[0], n-i..=n+j));
                for k in 0..n-i-j {
                    row[k] = -(row[k + 1] + row[k] * j as f64) / (j + 1) as f64 / y;
                }
            }
            for k in 0..n-i {
                d[k] = (d[k + 1] - d[k] * i as f64) / (i + 1) as f64 / x;
            }
        }
        let mut factors = vec![lc-x; n];
        factors.push(T::one());
        factors.resize(2*n+1,bic-y);
        let lift = |factors: &[T]| {
            let terms: Vec<_> = coeffs.iter()
                .map(|(weight, range)| (*weight, &factors[range.clone()]))
                .collect();
            T::sum_product_terms(&terms)
        };
        let multiplier = lift(&factors);
        factors[n] = bic;
        return (multiplier, lift(&factors));
    }
    let curvature = h - g;
    let lift = |value, grad, xx, xy, yy| {
        T::lift_jet2(
            &[lc, bic],
            value,
            &Jet2Term {
                grad,
                hess: [[xx, xy], [xy, yy]],
            },
        )
    };
    // Differentiate y*ILM separately since an individual ILM partial may
    // be below binary64 range even for a normal loss ratio.
    let multiplier = lift(
        ilm,
        [g / x, -g / y],
        curvature / x / x,
        -h / x / y,
        (h + g) / y / y,
    );
    let capital = lift(
        y * ilm,
        [g * y / x, scaled(ilm) - g],
        curvature * y / x / x,
        -curvature / x,
        curvature / y,
    );
    (multiplier, capital)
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
        if spec
            .annual_operational_losses
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
        {
            return Err(OperationalRiskSmaError::InvalidLossHistory);
        }

        let bi = business_indicator(components, 1e9);
        if !bi.all_lanes_finite() || bi.val() < 0.0 {
            return Err(OperationalRiskSmaError::InvalidBusinessIndicator);
        }

        let start = spec.annual_operational_losses.len().saturating_sub(10);
        let loss_window = &spec.annual_operational_losses[start..];
        let mut total = OrderedRiskSum::default();
        for &loss in loss_window {
            total.add(loss);
        }
        let sum = total.uncompensated_value();
        let years = loss_window.len().max(1) as f64;
        let average_loss = sum / years;
        let lc = if average_loss.val().is_normal() {
            average_loss * 15.
        } else {
            // A rounded zero average can still represent a positive loss component.
            sum * (15. / years)
        };

        let (bucket, bic) = business_indicator_component(bi, 1e9);
        let (ilm, capital) = if bucket == 1 || loss_window.len() < 5 {
            (T::one(), bic)
        } else {
            // The loss derivative of x^0.8 is singular at zero.
            if lc.val() == 0. && lc.has_nonzero_derivative_lanes() {
                return Err(OperationalRiskSmaError::NonFiniteResult);
            }
            loss_adjusted_capital(lc, bic)
        };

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
