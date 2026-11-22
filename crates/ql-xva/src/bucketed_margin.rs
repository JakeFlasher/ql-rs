//! Versioned, checked bucketed vega/curvature margin convention.

use crate::{MarginDerivativeScope, SensitivityImScalar, SimmRiskClass};
use std::collections::BTreeMap;

fn jets_equal<T: ql_ad::Real>(left: T, right: T) -> bool {
    // `Real::PartialEq` intentionally compares only primals.  At the rare
    // clamp-contact diagnostic, Debug exposes every stored first/second lane
    // for Dual/Dual2, allowing the branch test to distinguish an identity
    // from a true jet mismatch without changing the public trait.
    if left.val() == 0.0
        && right.val() == 0.0
        && !left.has_nonzero_derivative_lanes()
        && !right.has_nonzero_derivative_lanes()
    {
        return true;
    }
    format!("{left:?}") == format!("{right:?}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketedVolQuoteUnitV14 {
    DecimalNormal,
    DecimalLognormal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BucketedCurvatureConventionV14 {
    VegaMappedProxy,
    SymmetricRepricingProxy,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BucketedVegaFactorV14 {
    pub id: String,
    pub risk_class: SimmRiskClass,
    pub bucket_id: String,
    pub underlying_id: String,
    pub expiry_days: f64,
    pub underlying_tenor_years: f64,
    pub unit: BucketedVolQuoteUnitV14,
    pub risk_weight: f64,
    pub concentration_group: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BucketedVegaCurvatureImSpecV14 {
    pub parameter_version: String,
    pub factors: Vec<BucketedVegaFactorV14>,
    pub concentration_thresholds: Vec<f64>,
    pub within_bucket_correlations: Vec<Vec<Vec<f64>>>,
    pub between_bucket_correlations: Vec<Vec<f64>>,
    pub curvature_within_bucket_correlations: Vec<Vec<Vec<f64>>>,
    pub curvature_between_bucket_correlations: Vec<Vec<f64>>,
    pub curvature_convention: BucketedCurvatureConventionV14,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BucketedVegaInputV14<T> {
    pub factor_id: String,
    pub volatility: T,
    pub cash_vega_per_unit_vol: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BucketedCurvatureRepricingV14<T> {
    pub factor_id: String,
    pub base_value: T,
    pub up_value: T,
    pub down_value: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BucketedVegaCurvatureImResultV14<T> {
    pub vega_margin: T,
    pub curvature_margin: T,
    pub total: T,
    pub bucket_vega_margins: Vec<T>,
    pub bucket_curvature_margins: Vec<T>,
    pub non_differentiable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BucketedVegaCurvatureImErrorV14 {
    InvalidRegistry,
    InvalidUnits,
    InvalidCorrelation,
    MissingFactor,
    NonFinite,
    UnsupportedDerivativeOrder,
}

impl std::fmt::Display for BucketedVegaCurvatureImErrorV14 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidRegistry => "invalid bucketed factor registry",
            Self::InvalidUnits => "bucketed volatility units do not match the declared registry",
            Self::InvalidCorrelation => "bucketed correlation matrix is not symmetric PSD",
            Self::MissingFactor => "bucketed factor is missing or duplicated",
            Self::NonFinite => "bucketed input is non-finite",
            Self::UnsupportedDerivativeOrder => {
                "quote-redefined bucketed margin requires higher-order channels"
            }
        })
    }
}

impl std::error::Error for BucketedVegaCurvatureImErrorV14 {}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct BucketKey {
    class: usize,
    bucket: String,
}

#[derive(Clone, Debug)]
struct BucketLayout {
    key: BucketKey,
    factors: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct CheckedBucketedVegaCurvatureImModel {
    spec: BucketedVegaCurvatureImSpecV14,
    layouts: Vec<BucketLayout>,
    factor_bucket: Vec<usize>,
}

fn matrix_ok(m: &[Vec<f64>], n: usize) -> bool {
    if m.len() != n || m.iter().any(|r| r.len() != n) {
        return false;
    }
    for i in 0..n {
        if !m[i][i].is_finite() || (m[i][i] - 1.0).abs() > 1e-10 {
            return false;
        }
        for j in 0..n {
            if !m[i][j].is_finite() || (m[i][j] - m[j][i]).abs() > 1e-10 {
                return false;
            }
        }
    }
    // A Cholesky-style pivot test is sufficient for the small checked
    // correlation matrices used by this reduced convention.
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut x = m[i][j];
            for k in 0..j {
                x -= l[i][k] * l[j][k];
            }
            if i == j {
                if x < -1e-10 || !x.is_finite() {
                    return false;
                }
                l[i][j] = x.max(0.0).sqrt();
            } else if l[j][j] > 1e-14 {
                l[i][j] = x / l[j][j];
            } else if x.abs() > 1e-10 {
                return false;
            }
        }
    }
    true
}

impl CheckedBucketedVegaCurvatureImModel {
    pub fn new(
        spec: BucketedVegaCurvatureImSpecV14,
    ) -> Result<Self, BucketedVegaCurvatureImErrorV14> {
        if spec.parameter_version.trim().is_empty()
            || spec.factors.is_empty()
            || spec.concentration_thresholds.is_empty()
            || spec
                .concentration_thresholds
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(BucketedVegaCurvatureImErrorV14::InvalidRegistry);
        }
        let mut seen = BTreeMap::new();
        let mut layouts = Vec::<BucketLayout>::new();
        let mut factor_bucket = vec![0; spec.factors.len()];
        for (i, f) in spec.factors.iter().enumerate() {
            if f.id.trim().is_empty()
                || f.bucket_id.trim().is_empty()
                || f.underlying_id.trim().is_empty()
                || !f.expiry_days.is_finite()
                || f.expiry_days <= 0.0
                || !f.underlying_tenor_years.is_finite()
                || f.underlying_tenor_years < 0.0
                || !f.risk_weight.is_finite()
                || f.risk_weight < 0.0
                || seen.insert(f.id.clone(), i).is_some()
                || f.concentration_group >= spec.concentration_thresholds.len()
            {
                return Err(BucketedVegaCurvatureImErrorV14::InvalidRegistry);
            }
            let key = BucketKey {
                class: f.risk_class as usize,
                bucket: f.bucket_id.clone(),
            };
            let b = if let Some((j, _)) = layouts.iter().enumerate().find(|(_, x)| x.key == key) {
                j
            } else {
                layouts.push(BucketLayout {
                    key: key.clone(),
                    factors: Vec::new(),
                });
                layouts.len() - 1
            };
            layouts[b].factors.push(i);
            factor_bucket[i] = b;
        }
        if spec.within_bucket_correlations.len() != layouts.len()
            || spec.curvature_within_bucket_correlations.len() != layouts.len()
            || spec.between_bucket_correlations.len() != layouts.len()
            || spec.curvature_between_bucket_correlations.len() != layouts.len()
            || spec
                .between_bucket_correlations
                .iter()
                .any(|r| r.len() != layouts.len())
            || spec
                .curvature_between_bucket_correlations
                .iter()
                .any(|r| r.len() != layouts.len())
        {
            return Err(BucketedVegaCurvatureImErrorV14::InvalidCorrelation);
        }
        for (i, layout) in layouts.iter().enumerate() {
            if !matrix_ok(&spec.within_bucket_correlations[i], layout.factors.len())
                || !matrix_ok(
                    &spec.curvature_within_bucket_correlations[i],
                    layout.factors.len(),
                )
            {
                return Err(BucketedVegaCurvatureImErrorV14::InvalidCorrelation);
            }
        }
        if !matrix_ok(&spec.between_bucket_correlations, layouts.len())
            || !matrix_ok(&spec.curvature_between_bucket_correlations, layouts.len())
        {
            return Err(BucketedVegaCurvatureImErrorV14::InvalidCorrelation);
        }
        Ok(Self {
            spec,
            layouts,
            factor_bucket,
        })
    }

    pub fn spec(&self) -> &BucketedVegaCurvatureImSpecV14 {
        &self.spec
    }

    pub fn factors(&self) -> &[BucketedVegaFactorV14] {
        &self.spec.factors
    }

    fn inputs<T: SensitivityImScalar>(
        &self,
        vega: &[BucketedVegaInputV14<T>],
    ) -> Result<Vec<T>, BucketedVegaCurvatureImErrorV14> {
        if vega.len() != self.spec.factors.len() {
            return Err(BucketedVegaCurvatureImErrorV14::MissingFactor);
        }
        let mut out = vec![T::zero(); vega.len()];
        for (i, x) in vega.iter().enumerate() {
            let f = &self.spec.factors[i];
            if x.factor_id != f.id {
                return Err(BucketedVegaCurvatureImErrorV14::MissingFactor);
            }
            if !x.volatility.finite() || !x.cash_vega_per_unit_vol.finite() {
                return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
            }
            out[i] = x.volatility * x.cash_vega_per_unit_vol;
        }
        Ok(out)
    }

    fn aggregate<T: SensitivityImScalar>(
        &self,
        values: &[T],
        within: &[Vec<Vec<f64>>],
        between: &[Vec<f64>],
    ) -> Result<(T, Vec<T>, bool), BucketedVegaCurvatureImErrorV14> {
        let mut k = Vec::with_capacity(self.layouts.len());
        let mut s = Vec::with_capacity(self.layouts.len());
        let mut nondiff = false;
        let mut groups = std::collections::BTreeMap::new();
        for (i, f) in self.spec.factors.iter().enumerate() {
            *groups
                .entry((self.factor_bucket[i], f.concentration_group))
                .or_insert_with(T::zero) += values[i];
        }
        for (b, layout) in self.layouts.iter().enumerate() {
            let mut weighted = Vec::with_capacity(layout.factors.len());
            for &i in &layout.factors {
                let f = &self.spec.factors[i];
                let group_net = groups[&(b, f.concentration_group)];
                let threshold = self.spec.concentration_thresholds[f.concentration_group];
                let ratio = group_net.abs() / T::from_f64(threshold);
                let cr = if ratio.val() > 1.0 {
                    ratio.sqrt()
                } else {
                    if ratio.val() == 1.0 {
                        nondiff = true;
                    }
                    T::one()
                };
                weighted.push(values[i] * T::from_f64(f.risk_weight) * cr);
            }
            if weighted.iter().any(|x| !x.finite()) {
                return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
            }
            let zero_active = weighted.iter().any(|x| x.has_nonzero_derivative_lanes());
            let mut q2 = T::zero();
            for i in 0..weighted.len() {
                for j in 0..weighted.len() {
                    q2 += T::from_f64(within[b][i][j]) * weighted[i] * weighted[j];
                }
            }
            if !q2.finite() {
                return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
            }
            let q2_nonnegative = q2.max_val(T::zero());
            let kb = if q2_nonnegative.val() == 0.0 {
                if zero_active || q2_nonnegative.has_nonzero_derivative_lanes() {
                    nondiff = true;
                }
                T::zero()
            } else {
                q2_nonnegative.sqrt()
            };
            let sum = weighted.iter().copied().fold(T::zero(), |a, x| a + x);
            let sb = sum.max_val(-kb).min_val(kb);
            // At a clamp contact compare the complete stored jets, not only
            // the primal magnitudes.  A one-factor `sum == Kb` identity is
            // therefore smooth, while a multi-factor contact with differing
            // first/second lanes is explicitly diagnosed.
            if (sum.val() == kb.val() && !jets_equal(sum, kb))
                || (sum.val() == -kb.val() && !jets_equal(sum, -kb))
            {
                nondiff = true;
            }
            k.push(kb);
            s.push(sb);
        }
        let mut total2 = T::zero();
        for i in 0..k.len() {
            total2 += k[i] * k[i] - s[i] * s[i];
            for j in 0..k.len() {
                total2 += T::from_f64(between[i][j]) * s[i] * s[j];
            }
        }
        if !total2.finite() {
            return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
        }
        let total2_nonnegative = total2.max_val(T::zero());
        let margin = if total2_nonnegative.val() == 0.0 {
            if total2_nonnegative.has_nonzero_derivative_lanes() {
                nondiff = true;
            }
            T::zero()
        } else {
            total2_nonnegative.sqrt()
        };
        if !margin.finite() {
            return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
        }
        Ok((margin, k, nondiff))
    }

    pub fn evaluate<T: SensitivityImScalar>(
        &self,
        delta_margin: T,
        vega: &[BucketedVegaInputV14<T>],
        repricing: Option<&[BucketedCurvatureRepricingV14<T>]>,
        scope: MarginDerivativeScope,
    ) -> Result<BucketedVegaCurvatureImResultV14<T>, BucketedVegaCurvatureImErrorV14> {
        if !delta_margin.finite() {
            return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
        }
        if scope == MarginDerivativeScope::QuoteRedefinedMargin && T::ORDER > 0 {
            return Err(BucketedVegaCurvatureImErrorV14::UnsupportedDerivativeOrder);
        }
        let values = self.inputs(vega)?;
        let (vega_margin, bucket_vega_margins, mut nondiff) = self.aggregate(
            &values,
            &self.spec.within_bucket_correlations,
            &self.spec.between_bucket_correlations,
        )?;
        let curvature_values = match self.spec.curvature_convention {
            BucketedCurvatureConventionV14::VegaMappedProxy => self
                .spec
                .factors
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let scale = 0.5 * (1.0_f64).min(14.0 / f.expiry_days);
                    values[i] * T::from_f64(scale)
                })
                .collect::<Vec<_>>(),
            BucketedCurvatureConventionV14::SymmetricRepricingProxy => {
                let xs = repricing.ok_or(BucketedVegaCurvatureImErrorV14::MissingFactor)?;
                if xs.len() != self.spec.factors.len() {
                    return Err(BucketedVegaCurvatureImErrorV14::MissingFactor);
                }
                xs.iter()
                    .enumerate()
                    .map(|(i, x)| {
                        if x.factor_id != self.spec.factors[i].id {
                            return Err(BucketedVegaCurvatureImErrorV14::MissingFactor);
                        }
                        if !x.base_value.finite() || !x.up_value.finite() || !x.down_value.finite()
                        {
                            return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
                        }
                        Ok(
                            (x.up_value + x.down_value - T::from_f64(2.0) * x.base_value)
                                * T::from_f64(0.5),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        let (curvature_margin, bucket_curvature_margins, curvature_kink) = self.aggregate(
            &curvature_values,
            &self.spec.curvature_within_bucket_correlations,
            &self.spec.curvature_between_bucket_correlations,
        )?;
        nondiff |= curvature_kink;
        let total = delta_margin + vega_margin + curvature_margin;
        if !total.finite() {
            return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
        }
        Ok(BucketedVegaCurvatureImResultV14 {
            vega_margin,
            curvature_margin,
            total,
            bucket_vega_margins,
            bucket_curvature_margins,
            non_differentiable: nondiff,
        })
    }
}

pub type BucketedVolQuoteUnit = BucketedVolQuoteUnitV14;
pub type BucketedCurvatureConvention = BucketedCurvatureConventionV14;
pub type BucketedVegaFactor = BucketedVegaFactorV14;
pub type BucketedVegaCurvatureImSpec = BucketedVegaCurvatureImSpecV14;
pub type BucketedVegaInput<T> = BucketedVegaInputV14<T>;
pub type BucketedCurvatureRepricing<T> = BucketedCurvatureRepricingV14<T>;
pub type BucketedVegaCurvatureImResult<T> = BucketedVegaCurvatureImResultV14<T>;
pub type BucketedVegaCurvatureImError = BucketedVegaCurvatureImErrorV14;
