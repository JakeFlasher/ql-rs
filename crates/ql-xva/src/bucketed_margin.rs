//! Versioned, checked bucketed vega/curvature margin convention.

use crate::sa_cva::{capped_bucket_norm, net_sensitivities};
use crate::simm::margin_cash_product;
use crate::{MarginDerivativeScope, SensitivityImScalar, SimmRiskClass};
use ql_ad::ScaledJetCoeff;
use std::collections::BTreeMap;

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
    /// Nonnegative volatility in the registry's decimal quote unit.
    pub volatility: T,
    /// Signed sensitivity to one unit of decimal volatility.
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
    factor_group: Vec<usize>,
    groups: Vec<Vec<usize>>,
}

fn matrix_ok(m: &[Vec<f64>], n: usize) -> bool {
    m.len() == n && crate::frtb::psd_symmetric(m, "bucketed margin").is_ok()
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
        let mut factor_group = Vec::with_capacity(spec.factors.len());
        let mut groups = Vec::<Vec<usize>>::new();
        let mut group_index = BTreeMap::new();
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
            let group = *group_index
                .entry((b, f.concentration_group))
                .or_insert_with(|| {
                    groups.push(Vec::new());
                    groups.len() - 1
                });
            groups[group].push(i);
            factor_group.push(group);
        }
        if spec.within_bucket_correlations.len() != layouts.len()
            || spec.curvature_within_bucket_correlations.len() != layouts.len()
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
            factor_group,
            groups,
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
    ) -> Result<Vec<[T; 3]>, BucketedVegaCurvatureImErrorV14> {
        if vega.len() != self.spec.factors.len() {
            return Err(BucketedVegaCurvatureImErrorV14::MissingFactor);
        }
        let mut out = Vec::with_capacity(vega.len());
        for (i, x) in vega.iter().enumerate() {
            let f = &self.spec.factors[i];
            if x.factor_id != f.id {
                return Err(BucketedVegaCurvatureImErrorV14::MissingFactor);
            }
            if !x.volatility.finite() || !x.cash_vega_per_unit_vol.finite() {
                return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
            }
            if x.volatility.val() < 0. {
                return Err(BucketedVegaCurvatureImErrorV14::InvalidUnits);
            }
            out.push([x.volatility, x.cash_vega_per_unit_vol, T::one()]);
        }
        Ok(out)
    }

    fn aggregate<T: SensitivityImScalar>(
        &self,
        values: &[[T; 3]],
        within: &[Vec<Vec<f64>>],
        between: &[Vec<f64>],
    ) -> Result<(T, Vec<T>, bool), BucketedVegaCurvatureImErrorV14> {
        let mut k = Vec::with_capacity(self.layouts.len());
        let mut s = Vec::with_capacity(self.layouts.len());
        let mut nondiff = false;
        let mut concentration = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            let group_net =
                net_sensitivities(group.iter().map(|&i| margin_cash_product(values[i]))).abs();
            if !group_net.finite() {
                return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
            }
            let threshold =
                self.spec.concentration_thresholds[self.spec.factors[group[0]].concentration_group];
            nondiff |= group_net.val() == threshold;
            let cr = if group_net.val() <= threshold {
                T::one()
            } else if (group_net.val() / threshold).is_finite() {
                (group_net / threshold).sqrt()
            } else {
                group_net.sqrt() / threshold.sqrt()
            };
            concentration.push((cr, group_net));
        }
        let nonfinite = |_| BucketedVegaCurvatureImErrorV14::NonFinite;
        for (b, layout) in self.layouts.iter().enumerate() {
            let mut weighted = Vec::with_capacity(layout.factors.len());
            for &i in &layout.factors {
                let w = self.spec.factors[i].risk_weight;
                let (cr, net) = concentration[self.factor_group[i]];
                let [vol, vega, scale] = values[i];
                let weight = T::from_f64(w);
                let mut ws = margin_cash_product([vol, vega, scale, weight, cr]);
                if !ws.finite() && !cr.finite() {
                    // For a tiny group net the concentration Hessian alone
                    // can overflow. Differentiate v · w · sqrt(net / t) jointly.
                    let v = margin_cash_product(values[i]);
                    let t = self.spec.concentration_thresholds
                        [self.spec.factors[i].concentration_group];
                    let d = ScaledJetCoeff::from_f64(net.val().sqrt()) * w / t.sqrt();
                    let cross = d * 0.5 / net.val();
                    ws = T::lift_jet2_fn(
                        &[v, net],
                        (d * v.val()).to_f64(),
                        |i| if i == 0 { d } else { cross * v.val() },
                        |i, j| match i + j {
                            0 => ScaledJetCoeff::ZERO,
                            1 => cross,
                            _ => cross * (-0.5) * v.val() / net.val(),
                        },
                    );
                }
                weighted.push(ws);
            }
            let sum = net_sensitivities(weighted.iter().copied());
            if !sum.finite() {
                return Err(BucketedVegaCurvatureImErrorV14::NonFinite);
            }
            let (kb, zero) =
                crate::sa_cva::norm_v16(&weighted, |i, j| T::from_f64(within[b][i][j]))
                    .map_err(nonfinite)?;
            nondiff |= zero
                && weighted
                    .iter()
                    .any(|x| x.val() != 0. || x.has_nonzero_derivative_lanes());
            // At a clamp contact compare the complete jets. A one-factor
            // identity is smooth, a competing first or second derivative is not.
            if sum.val().abs() == kb.val() {
                let contact = if sum.val() < 0. { -kb } else { kb };
                nondiff |= (sum - contact).has_nonzero_derivative_lanes();
            }
            k.push(kb);
            s.push(sum.max_val(-kb).min_val(kb));
        }
        let margin = capped_bucket_norm(&k, &s, between).map_err(nonfinite)?;
        nondiff |= margin.val() == 0. && k.iter().any(|v| v.val() != 0.);
        Ok((margin, k, nondiff))
    }

    /// Adds the supplied `delta_margin` to the two proxy margins. Supply
    /// a nonnegative amount for gross IM. Signed adjustments are accepted.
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
                    [values[i][0], values[i][1], T::from_f64(scale)]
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
                        let half = ScaledJetCoeff::from_f64(0.5);
                        Ok([
                            T::sum_products(&[
                                (half, [x.up_value]),
                                (half, [x.down_value]),
                                (ScaledJetCoeff::from_f64(-1.), [x.base_value]),
                            ]),
                            T::one(),
                            T::one(),
                        ])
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
        let total = net_sensitivities([delta_margin, vega_margin, curvature_margin].into_iter());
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
