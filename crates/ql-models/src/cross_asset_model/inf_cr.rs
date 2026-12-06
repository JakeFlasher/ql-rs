//! Dodgson-Kainth Inflation (`InfDkComponent`) and Gaussian LGM1F Credit (`CrLgm1fComponent`)
//! components for [`super::CrossAssetModel`].

use super::CrossAssetError;
use super::lgm1f::IrLgm1fParametrization;
use ql_ad::Real;
use ql_curves::YieldTermStructure;

/// Dodgson-Kainth (`INF-DK`) 1-factor Gaussian inflation component $(H_I(t), \alpha_I(t))$.
///
/// Driven by one Brownian motion $W_I(t)$ generating two drift-free state variables:
/// $dz_I(t) = \alpha_I(t)\,dW_I(t)$ and $dy_I(t) = H_I(t)\alpha_I(t)\,dW_I(t)$.
#[derive(Clone, Debug, PartialEq)]
pub struct InfDkComponent<T: Real = f64> {
    currency_idx: usize,
    base_cpi: T,
    lgm: IrLgm1fParametrization<T>,
}

impl<T: Real> InfDkComponent<T> {
    /// Creates a Dodgson-Kainth inflation component from an [`IrLgm1fParametrization`].
    pub fn new(
        currency_idx: usize,
        base_cpi: T,
        lgm: IrLgm1fParametrization<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !base_cpi.all_lanes_finite() || base_cpi.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput(
                    "base_cpi must be finite and strictly positive",
                ));
            }
            Ok(Self {
                currency_idx,
                base_cpi,
                lgm,
            })
        })
    }

    /// Constant Hull-White adaptor constructor for Dodgson-Kainth inflation.
    pub fn from_hull_white_constant(
        currency_idx: usize,
        base_cpi: T,
        reversion: T,
        hw_sigma: T,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let lgm = IrLgm1fParametrization::from_hull_white_constant(reversion, hw_sigma)?;
            Self::new(currency_idx, base_cpi, lgm)
        })
    }

    /// Piecewise-constant $(\kappa_I(t), \alpha_I(t))$ constructor for Dodgson-Kainth inflation.
    pub fn from_lgm_piecewise(
        currency_idx: usize,
        base_cpi: T,
        times: Vec<f64>,
        reversions: Vec<T>,
        alphas: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let lgm = IrLgm1fParametrization::from_lgm_piecewise(times, reversions, alphas)?;
            Self::new(currency_idx, base_cpi, lgm)
        })
    }

    /// Nominal currency index associated with this inflation index (`0` = domestic, `1..C` = foreign).
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.currency_idx
    }

    /// Base CPI level $I(0) > 0$.
    #[inline]
    pub fn base_cpi(&self) -> T {
        self.base_cpi
    }

    /// Underlying LGM1F parameterization $(H_I(t), \alpha_I(t))$.
    #[inline]
    pub fn lgm(&self) -> &IrLgm1fParametrization<T> {
        &self.lgm
    }

    /// Evaluates $H_I(t)$.
    #[inline]
    pub fn h(&self, t: f64) -> T {
        self.lgm.h(t)
    }

    /// Evaluates $\alpha_I(t)$.
    #[inline]
    pub fn alpha(&self, t: f64) -> T {
        self.lgm.alpha(t)
    }

    /// Evaluates $\zeta_I(t) = \int_0^t \alpha_I(u)^2\,du$.
    #[inline]
    pub fn zeta(&self, t: f64) -> T {
        self.lgm.zeta(t)
    }
}

/// Gaussian 1-factor LGM credit component (`CR-LGM1F`) $(H_{\mathrm{cr}}(t), \alpha_{\mathrm{cr}}(t))$.
///
/// Driven by one Brownian motion $W_{\mathrm{cr}}(t)$ generating two drift-free state variables:
/// $dz_{\mathrm{cr}}(t) = \alpha_{\mathrm{cr}}(t)\,dW_{\mathrm{cr}}(t)$ and
/// $dy_{\mathrm{cr}}(t) = H_{\mathrm{cr}}(t)\alpha_{\mathrm{cr}}(t)\,dW_{\mathrm{cr}}(t)$.
#[derive(Clone, Debug, PartialEq)]
pub struct CrLgm1fComponent<T: Real = f64> {
    currency_idx: usize,
    lgm: IrLgm1fParametrization<T>,
}

impl<T: Real> CrLgm1fComponent<T> {
    /// Creates a Gaussian LGM1F credit component associated with currency `currency_idx`.
    pub fn new(
        currency_idx: usize,
        lgm: IrLgm1fParametrization<T>,
    ) -> Result<Self, CrossAssetError> {
        Ok(Self { currency_idx, lgm })
    }

    /// Constant Hull-White adaptor constructor for Gaussian LGM1F credit.
    pub fn from_hull_white_constant(
        currency_idx: usize,
        reversion: T,
        hw_sigma: T,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let lgm = IrLgm1fParametrization::from_hull_white_constant(reversion, hw_sigma)?;
            Ok(Self { currency_idx, lgm })
        })
    }

    /// Piecewise-constant $(\kappa_{\mathrm{cr}}(t), \alpha_{\mathrm{cr}}(t))$ constructor for Gaussian credit.
    pub fn from_lgm_piecewise(
        currency_idx: usize,
        times: Vec<f64>,
        reversions: Vec<T>,
        alphas: Vec<T>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let lgm = IrLgm1fParametrization::from_lgm_piecewise(times, reversions, alphas)?;
            Ok(Self { currency_idx, lgm })
        })
    }

    /// Currency index of credit-linked cashflows (`0` = domestic, `1..C` = foreign).
    #[inline]
    pub fn currency_idx(&self) -> usize {
        self.currency_idx
    }

    /// Underlying LGM1F hazard parameterization $(H_{\mathrm{cr}}(t), \alpha_{\mathrm{cr}}(t))$.
    #[inline]
    pub fn lgm(&self) -> &IrLgm1fParametrization<T> {
        &self.lgm
    }

    /// Evaluates $H_{\mathrm{cr}}(t)$.
    #[inline]
    pub fn h(&self, t: f64) -> T {
        self.lgm.h(t)
    }

    /// Evaluates $\alpha_{\mathrm{cr}}(t)$.
    #[inline]
    pub fn alpha(&self, t: f64) -> T {
        self.lgm.alpha(t)
    }

    /// Evaluates $\zeta_{\mathrm{cr}}(t) = \int_0^t \alpha_{\mathrm{cr}}(u)^2\,du$.
    #[inline]
    pub fn zeta(&self, t: f64) -> T {
        self.lgm.zeta(t)
    }

    /// Standalone conditional survival probability $S(t, T; z_{\mathrm{cr}})$ consistent with
    /// initial survival curve $S(0, T) = \text{survival\_curve.discount\_factor}(T)$:
    /// $$S(t, T; z_{\mathrm{cr}}) = \frac{S(0, T)}{S(0, t)}\exp\Bigl(-(H_{\mathrm{cr}}(T) - H_{\mathrm{cr}}(t)) z_{\mathrm{cr}} - \tfrac{1}{2}\bigl(H_{\mathrm{cr}}(T)^2 - H_{\mathrm{cr}}(t)^2\bigr)\zeta_{\mathrm{cr}}(t)\Bigr).$$
    ///
    /// Expects a standalone credit-LGM-numeraire state $z_{\mathrm{cr}}^{\mathrm{LGM}}$ rather than
    /// the coupled drift-free `(z_cr, y_cr)` state propagated by [`super::CrossAssetStepPropagator`];
    /// for coupled cross-asset simulation states, use [`super::CrossAssetModel::cr_lgm1f_survival`].
    #[inline]
    pub fn conditional_survival_probability(
        &self,
        survival_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_cr: T,
    ) -> T {
        self.lgm.discount_bond(survival_curve, t, big_t, z_cr)
    }

    /// Checked standalone conditional survival probability requiring $0 \le t \le T$.
    ///
    /// Expects a standalone credit-LGM-numeraire state $z_{\mathrm{cr}}^{\mathrm{LGM}}$; for
    /// coupled `(z_cr, y_cr)` states propagated by [`super::CrossAssetStepPropagator`], use
    /// [`super::CrossAssetModel::cr_lgm1f_survival`].
    pub fn try_conditional_survival_probability(
        &self,
        survival_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_cr: T,
    ) -> Result<T, CrossAssetError> {
        self.lgm.try_discount_bond(survival_curve, t, big_t, z_cr)
    }
}
