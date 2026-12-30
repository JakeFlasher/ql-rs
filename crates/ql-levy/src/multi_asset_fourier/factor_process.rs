use super::{
    Cx, GaussianSingularGap, apply_spread_parity, gaussian_spread, validate_hurd_zhou_contour,
};
use crate::time_changed_and_sato::PricingExponent;
use crate::{
    BlackScholesLevy, CgmyProcess, KouJumpDiffusion, LevyModel, MertonJumpDiffusion, QlError,
    VarianceGamma,
};
use ql_ad::{Real, ScaledJetCoeff};
use ql_instruments::OptionType;

/// Heterogeneous sum type wrapping every built-in [`LevyModel`] for multi-factor composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LevyComponent<T: Real = f64> {
    BlackScholes(BlackScholesLevy<T>),
    VarianceGamma(VarianceGamma<T>),
    Merton(MertonJumpDiffusion<T>),
    Kou(KouJumpDiffusion<T>),
    Cgmy(CgmyProcess<T>),
}

macro_rules! impl_levy_component_from {
    ($($variant:ident($inner:ident)),+ $(,)?) => {
        $(
            impl<T: Real> From<$inner<T>> for LevyComponent<T> {
                fn from(v: $inner<T>) -> Self {
                    Self::$variant(v)
                }
            }
        )+
    };
}

impl_levy_component_from!(
    BlackScholes(BlackScholesLevy),
    VarianceGamma(VarianceGamma),
    Merton(MertonJumpDiffusion),
    Kou(KouJumpDiffusion),
    Cgmy(CgmyProcess),
);

macro_rules! dispatch_levy_component {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            Self::BlackScholes($m) => $body,
            Self::VarianceGamma($m) => $body,
            Self::Merton($m) => $body,
            Self::Kou($m) => $body,
            Self::Cgmy($m) => $body,
        }
    };
}

impl<T: Real> LevyModel<T> for LevyComponent<T> {
    fn exponential_moment_is_finite(&self, beta: f64) -> Result<Option<bool>, &'static str> {
        dispatch_levy_component!(self, m => m.exponential_moment_is_finite(beta))
    }

    fn gaussian_diffusion_vol(&self) -> Option<T> {
        dispatch_levy_component!(self, m => m.gaussian_diffusion_vol())
    }

    fn conditional_merton(&self) -> Option<MertonJumpDiffusion<T>> {
        dispatch_levy_component!(self, m => m.conditional_merton())
    }

    fn conditional_component(&self) -> Option<Self> {
        dispatch_levy_component!(self, m => m.conditional_component())
    }

    fn tilted_real_exponent(&self, u: T, beta: T) -> Option<T> {
        dispatch_levy_component!(self, m => m.tilted_real_exponent(u, beta))
    }

    fn centered_exponent(&self, u: T, beta: T) -> Option<(T, T)> {
        dispatch_levy_component!(self, m => m.centered_exponent(u, beta))
    }

    fn centered_increment(&self, u: T, eta: T, a: T, b: T, step: T) -> Option<(T, T)> {
        dispatch_levy_component!(self, m => m.centered_increment(u, eta, a, b, step))
    }

    fn martingale_compensator(&self) -> T {
        dispatch_levy_component!(self, m => m.martingale_compensator())
    }

    fn char_exponent(&self, u: T) -> (T, T) {
        dispatch_levy_component!(self, m => m.char_exponent(u))
    }

    fn char_exponent_shifted(&self, u: T, beta: T) -> (T, T) {
        dispatch_levy_component!(self, m => m.char_exponent_shifted(u, beta))
    }

    fn cumulants(&self, rate: T, div_yield: T, expiry: T) -> (T, T, T) {
        dispatch_levy_component!(self, m => m.cumulants(rate, div_yield, expiry))
    }
}

/// Marginal log-return cumulants $(c_1, c_2, c_4)$ at expiry $T$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarginalCumulants<T: Real = f64> {
    pub c1: T,
    pub c2: T,
    pub c4: T,
}

#[inline]
fn require_moment_finite<T: Real, M: LevyModel<T>>(
    model: &M,
    beta: f64,
    context: &'static str,
) -> Result<(), QlError> {
    if !beta.is_finite() {
        return Err(QlError::InvalidArgument(context));
    }
    match model.exponential_moment_is_finite(beta)? {
        Some(true) => Ok(()),
        Some(false) | None => Err(QlError::InvalidArgument(context)),
    }
}

// The public drift is defined against the uncentered Lévy process.
// Pricing must pair any centered exponent with its own compensator.
#[derive(Clone, Copy)]
enum ExponentBasis {
    Raw,
    Pricing,
}
impl ExponentBasis {
    fn compensator<T: Real>(self, m: &impl LevyModel<T>) -> T {
        match self {
            Self::Raw => m.martingale_compensator(),
            Self::Pricing => m.pricing_compensator(),
        }
    }

    fn factor_moment<T: Real>(self, m: &impl LevyModel<T>, a: T) -> T {
        match self {
            Self::Raw => m.char_exponent_shifted(T::zero(), a).0,
            Self::Pricing => m.pricing_exponent(T::zero(), a).0,
        }
    }
}

#[inline]
pub(super) fn pricing_unit_cumulants<T: Real, M: LevyModel<T>>(model: &M) -> (T, T, T) {
    let (c1_rn, c2, c4) = model.cumulants(T::zero(), T::zero(), T::one());
    let k1 = c1_rn - model.pricing_compensator();
    (k1, c2, c4)
}

// Keep both standard deviations unsquared until we know the loadings and
// clock. A reciprocal change of factor units leaves all moments unchanged.
#[derive(Clone, Copy)]
struct FactorVariance<T>(T, T);

impl<T: Real> FactorVariance<T> {
    fn of(model: &impl LevyModel<T>) -> Self {
        if let Some(s) = model.gaussian_diffusion_vol() {
            Self(s, s)
        } else {
            Self(model.cumulants(T::zero(), T::zero(), T::one()).1, T::one())
        }
    }

    fn covariance(self, a: T, b: T, t: T) -> T {
        T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [a, self.0, b, self.1, t])])
    }
}

fn loaded_cumulants<T: Real>(model: &impl LevyModel<T>, a: T, t: T) -> MarginalCumulants<T> {
    if let Some(s) = model.gaussian_diffusion_vol() {
        let variance = FactorVariance(s, s).covariance(a, a, t);
        return MarginalCumulants {
            c1: -variance * 0.5,
            c2: variance,
            c4: T::zero(),
        };
    }
    let one = ScaledJetCoeff::from_f64(1.);
    let (u, v, w) = pricing_unit_cumulants(model);
    let shift = ExponentBasis::Pricing.factor_moment(model, a);
    MarginalCumulants {
        c1: T::sum_products(&[(one, [a, u, t]), (-one, [T::one(), shift, t])]),
        c2: FactorVariance(v, T::one()).covariance(a, a, t),
        c4: T::sum_products(&[(one, [a, a, a, a, w, t])]),
    }
}

impl<T: Real> MarginalCumulants<T> {
    fn add(&mut self, other: Self) {
        self.c1 += other.c1;
        self.c2 += other.c2;
        self.c4 += other.c4;
    }

    fn checked(self) -> Result<Self, QlError> {
        if self.c2.val() < 0.
            || ![self.c1, self.c2, self.c4]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            Err(QlError::InvalidArgument(
                "invalid loaded marginal cumulants",
            ))
        } else {
            Ok(self)
        }
    }
}

fn finite_covariance<T: Real>(x: T) -> Result<T, QlError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(QlError::InvalidArgument("non-finite log-return covariance"))
}

// Correlation is invariant to a separate change of units on either
// marginal. Normalize before squaring even when a unit variance would
// itself underflow. The binary scales cancel from every derivative.
fn factor_correlation<T: Real>(terms: &[(FactorVariance<T>, [T; 2])]) -> Result<T, QlError> {
    let shifts = [0, 1].map(|i| {
        terms
            .iter()
            .filter_map(|(v, a)| {
                let weight =
                    ScaledJetCoeff::from_f64(v.0.val()) * v.1.val() * a[i].val() * a[i].val();
                (!weight.is_zero()).then_some(weight.exp2.div_euclid(2))
            })
            .max()
    });
    let [Some(x), Some(y)] = shifts else {
        return Err(QlError::InvalidArgument(
            "correlation undefined for zero-variance marginal",
        ));
    };
    let scales = [x, y];
    let cov = |i: usize, j: usize| {
        let w = ScaledJetCoeff::from_f64(1.).scale_exp2(-scales[i] - scales[j]);
        let mut out = T::zero();
        for &(v, a) in terms {
            out += T::sum_products(&[(w, [v.0, a[i], v.1, a[j]])]);
        }
        out
    };
    finite_covariance(cov(0, 1) / (cov(0, 0).sqrt() * cov(1, 1).sqrt()))
}

/// General $d$-asset Ballotta–Bonfiglioli (2016) linear factor Lévy process:
/// $X_j(T) = \mu_j T + \sum_{k=1}^F A_{jk} Z_k(T) + Y_j(T)$, $j = 0, \dots, d - 1$.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiAssetFactorLevy<
    T: Real = f64,
    Z: LevyModel<T> = LevyComponent<T>,
    Y: LevyModel<T> = LevyComponent<T>,
> {
    pub factors: Vec<Z>,
    /// $d \times F$ factor loading matrix (`loadings[j][k]` $= A_{jk}$).
    pub loadings: Vec<Vec<T>>,
    pub idiosyncratic: Vec<Y>,
    pub risk_free_rate: T,
    pub dividend_yields: Vec<T>,
}

impl<T: Real, Z: LevyModel<T>, Y: LevyModel<T>> MultiAssetFactorLevy<T, Z, Y> {
    /// Construct and validate a $d$-asset linear factor Lévy model.
    pub fn new(
        factors: Vec<Z>,
        loadings: Vec<Vec<T>>,
        idiosyncratic: Vec<Y>,
        risk_free_rate: T,
        dividend_yields: Vec<T>,
    ) -> Result<Self, QlError> {
        let model = Self {
            factors,
            loadings,
            idiosyncratic,
            risk_free_rate,
            dividend_yields,
        };
        model.validate()?;
        Ok(model)
    }

    pub fn dimension(&self) -> usize {
        self.idiosyncratic.len()
    }

    pub fn num_factors(&self) -> usize {
        self.factors.len()
    }

    /// Certify dimensions, finiteness, and finite stock martingale moments for every component.
    pub fn validate(&self) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.idiosyncratic.len();
            let f = self.factors.len();
            if d == 0 || self.dividend_yields.len() != d || self.loadings.len() != d {
                return Err(QlError::InvalidArgument(
                    "inconsistent multi-asset factor Levy dimensions",
                ));
            }
            if !self.risk_free_rate.all_lanes_finite()
                || self.dividend_yields.iter().any(|q| !q.all_lanes_finite())
            {
                return Err(QlError::InvalidArgument(
                    "multi-asset factor Levy rates and yields must be finite",
                ));
            }
            for row in &self.loadings {
                if row.len() != f || row.iter().any(|a| !a.all_lanes_finite()) {
                    return Err(QlError::InvalidArgument(
                        "invalid multi-asset factor loading matrix",
                    ));
                }
            }
            for y in &self.idiosyncratic {
                require_moment_finite(y, 1.0, "idiosyncratic Levy process lacks stock moment")?;
                require_moment_finite(y, 0.0, "invalid idiosyncratic Levy process")?;
            }
            for (k, z) in self.factors.iter().enumerate() {
                require_moment_finite(z, 0.0, "invalid systematic factor Levy process")?;
                for row in &self.loadings {
                    require_moment_finite(
                        z,
                        row[k].val(),
                        "factor loading lies outside factor exponential-moment strip",
                    )?;
                }
            }
            for j in 0..d {
                let mu = self.drift_unchecked(j, ExponentBasis::Raw);
                if !mu.all_lanes_finite() {
                    return Err(QlError::InvalidArgument(
                        "non-finite multi-asset risk-neutral drift compensator",
                    ));
                }
            }
            Ok(())
        })
    }

    fn drift_unchecked(&self, asset: usize, basis: ExponentBasis) -> T {
        let mut mu = self.risk_free_rate - self.dividend_yields[asset]
            + basis.compensator(&self.idiosyncratic[asset]);
        for (z, &a) in self.factors.iter().zip(&self.loadings[asset]) {
            mu -= basis.factor_moment(z, a);
        }
        mu
    }

    /// Exact risk-neutral drift $\mu_j = r - q_j - \sum_k \psi_{Z_k}(-i A_{jk}) - \psi_{Y_j}(-i)$.
    pub fn risk_neutral_drift(&self, asset: usize) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if asset >= self.dimension() {
                return Err(QlError::InvalidArgument("asset index out of bounds"));
            }
            Ok(self.drift_unchecked(asset, ExponentBasis::Raw))
        })
    }

    /// Vector of all $d$ exact risk-neutral drift compensators.
    pub fn risk_neutral_drifts(&self) -> Result<Vec<T>, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            Ok((0..self.dimension())
                .map(|j| self.drift_unchecked(j, ExponentBasis::Raw))
                .collect())
        })
    }

    /// Validate that imaginary contour shifts $\epsilon \in \mathbb{R}^d$ lie inside the certified
    /// exponential-moment strip of every idiosyncratic and systematic factor process.
    pub fn validate_strip(&self, eps: &[f64]) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if eps.len() != self.dimension() || eps.iter().any(|e| !e.is_finite()) {
                return Err(QlError::InvalidArgument("invalid complex contour shifts"));
            }
            for (y, &e) in self.idiosyncratic.iter().zip(eps) {
                require_moment_finite(
                    y,
                    -e,
                    "damping contour violates idiosyncratic exponential-moment strip",
                )?;
            }
            for (k, z) in self.factors.iter().enumerate() {
                let beta_k: f64 = self
                    .loadings
                    .iter()
                    .zip(eps)
                    .map(|(row, &e)| -row[k].val() * e)
                    .sum();
                require_moment_finite(
                    z,
                    beta_k,
                    "damping contour violates factor exponential-moment strip",
                )?;
            }
            Ok(())
        })
    }

    /// Exact marginal cumulants $(c_1, c_2, c_4)$ of $X_j(T)$ at expiry $T$.
    pub fn marginal_cumulants(
        &self,
        asset: usize,
        expiry: T,
    ) -> Result<MarginalCumulants<T>, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if asset >= self.dimension() || !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument(
                    "invalid asset index or expiry for cumulants",
                ));
            }
            let mut cumulants = loaded_cumulants(&self.idiosyncratic[asset], T::one(), expiry);
            cumulants.c1 += (self.risk_free_rate - self.dividend_yields[asset]) * expiry;
            for (z, &a) in self.factors.iter().zip(&self.loadings[asset]) {
                cumulants.add(loaded_cumulants(z, a, expiry));
            }
            cumulants.checked()
        })
    }

    /// Exact pairwise log-return covariance $\operatorname{Cov}(X_i(T), X_j(T))$.
    pub fn covariance(&self, i: usize, j: usize, expiry: T) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            let d = self.dimension();
            if i >= d || j >= d || !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument(
                    "invalid indices or expiry for covariance",
                ));
            }
            let mut cov = if i == j {
                FactorVariance::of(&self.idiosyncratic[i]).covariance(T::one(), T::one(), expiry)
            } else {
                T::zero()
            };
            for (k, z) in self.factors.iter().enumerate() {
                cov += FactorVariance::of(z).covariance(
                    self.loadings[i][k],
                    self.loadings[j][k],
                    expiry,
                );
            }
            finite_covariance(cov)
        })
    }

    /// Full $d \times d$ log-return covariance matrix at expiry $T$.
    pub fn covariance_matrix(&self, expiry: T) -> Result<Vec<Vec<T>>, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry for covariance"));
            }
            let d = self.dimension();
            let factor_vars: Vec<_> = self.factors.iter().map(FactorVariance::of).collect();
            let mut mat = vec![vec![T::zero(); d]; d];
            for i in 0..d {
                for j in i..d {
                    let mut cov = if i == j {
                        FactorVariance::of(&self.idiosyncratic[i]).covariance(
                            T::one(),
                            T::one(),
                            expiry,
                        )
                    } else {
                        T::zero()
                    };
                    for (k, var) in factor_vars.iter().enumerate() {
                        cov += var.covariance(self.loadings[i][k], self.loadings[j][k], expiry);
                    }
                    mat[i][j] = finite_covariance(cov)?;
                    mat[j][i] = cov;
                }
            }
            Ok(mat)
        })
    }

    /// Exact time-invariant pairwise log-return linear correlation $\operatorname{Corr}(X_i, X_j)$.
    pub fn correlation(&self, i: usize, j: usize) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if i >= self.dimension() || j >= self.dimension() {
                return Err(QlError::InvalidArgument("invalid indices for correlation"));
            }
            let mut terms = Vec::with_capacity(self.factors.len() + 2);
            if i == j {
                terms.push((FactorVariance::of(&self.idiosyncratic[i]), [T::one(); 2]));
            } else {
                terms.push((
                    FactorVariance::of(&self.idiosyncratic[i]),
                    [T::one(), T::zero()],
                ));
                terms.push((
                    FactorVariance::of(&self.idiosyncratic[j]),
                    [T::zero(), T::one()],
                ));
            }
            for (k, z) in self.factors.iter().enumerate() {
                terms.push((
                    FactorVariance::of(z),
                    [self.loadings[i][k], self.loadings[j][k]],
                ));
            }
            factor_correlation(&terms)
        })
    }

    /// Joint characteristic exponent $\ln \Phi_T(u_1 + i\epsilon_1, \dots, u_d + i\epsilon_d)$.
    pub fn joint_char_exponent(&self, u: &[T], eps: &[T], expiry: T) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.dimension();
            if u.len() != d
                || eps.len() != d
                || u.iter().chain(eps).any(|x| !x.all_lanes_finite())
                || !expiry.all_lanes_finite()
                || expiry.val() < 0.0
            {
                return Err(QlError::InvalidArgument(
                    "invalid arguments for multi-asset joint characteristic exponent",
                ));
            }
            let eps_f64: Vec<f64> = eps.iter().map(|e| e.val()).collect();
            self.validate_strip(&eps_f64)?;
            let mut re = T::zero();
            let mut im = T::zero();
            for j in 0..d {
                let mu_j = self.drift_unchecked(j, ExponentBasis::Pricing);
                re -= eps[j] * mu_j;
                im += u[j] * mu_j;
                let (yr, yi) = self.idiosyncratic[j].pricing_exponent(u[j], -eps[j]);
                re += yr;
                im += yi;
            }
            for (k, z) in self.factors.iter().enumerate() {
                let mut uk = T::zero();
                let mut bk = T::zero();
                for j in 0..d {
                    let a = self.loadings[j][k];
                    uk += a * u[j];
                    bk -= a * eps[j];
                }
                let (zr, zi) = z.pricing_exponent(uk, bk);
                re += zr;
                im += zi;
            }
            let out = (re * expiry, im * expiry);
            if !out.0.all_lanes_finite() || !out.1.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite multi-asset characteristic exponent",
                ));
            }
            Ok(out)
        })
    }

    /// Joint characteristic function $\Phi_T(u + i\epsilon) = \mathbb{E}[e^{i(u+i\epsilon)^\top X(T)}]$.
    pub fn joint_char_function(&self, u: &[T], eps: &[T], expiry: T) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (er, ei) = self.joint_char_exponent(u, eps, expiry)?;
            let phi = Cx::new(er, ei).exp();
            if !phi.re.all_lanes_finite() || !phi.im.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite multi-asset characteristic function",
                ));
            }
            Ok((phi.re, phi.im))
        })
    }

    /// Extract a two-asset pair $(i, j)$ as a [`FactorLevyProcess2D`].
    pub fn pair_view(&self, i: usize, j: usize) -> Result<FactorLevyProcess2D<T, Z, Y>, QlError>
    where
        Z: Clone,
        Y: Clone,
    {
        ql_ad::TapeScope::probe(|| self.validate())?;
        let d = self.dimension();
        if i >= d || j >= d || i == j {
            return Err(QlError::InvalidArgument(
                "pair_view requires two distinct in-bounds asset indices",
            ));
        }
        let loadings = (0..self.factors.len())
            .map(|k| [self.loadings[i][k], self.loadings[j][k]])
            .collect();
        FactorLevyProcess2D::new(
            self.factors.clone(),
            loadings,
            [self.idiosyncratic[i].clone(), self.idiosyncratic[j].clone()],
            self.risk_free_rate,
            [self.dividend_yields[i], self.dividend_yields[j]],
        )
    }
}

#[inline]
fn exact_scalar_witness_match<T: Real>(a: T, b: T) -> bool {
    if a.val().to_bits() != b.val().to_bits() {
        return false;
    }
    let a_ad = a.has_nonzero_derivative_lanes();
    let b_ad = b.has_nonzero_derivative_lanes();
    if a_ad != b_ad {
        return false;
    }
    if !a_ad {
        return true;
    }
    format!("{a:?}") == format!("{b:?}")
}

#[derive(Clone, Copy)]
struct ExactBsCache<T: Real, Z, Y> {
    params: [T; 3],
    witness: [T; 5],
    factor_sigma: fn(&Z) -> T,
    idio_sigma: fn(&Y) -> T,
}

impl<T: Real, Z, Y> std::fmt::Debug for ExactBsCache<T, Z, Y> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactBsCache")
            .field("params", &self.params)
            .field("witness", &self.witness)
            .finish()
    }
}

/// Allocation-minimal bivariate Ballotta–Bonfiglioli (2016) linear factor Lévy process:
/// $X_j(T) = \mu_j T + \sum_{k=1}^F A_{jk} Z_k(T) + Y_j(T)$, $j \in \{1, 2\}$.
#[derive(Clone, Debug)]
pub struct FactorLevyProcess2D<
    T: Real = f64,
    Z: LevyModel<T> = LevyComponent<T>,
    Y: LevyModel<T> = LevyComponent<T>,
> {
    pub factors: Vec<Z>,
    /// Factor loadings `[A_{1k}, A_{2k}]` for each systematic factor $Z_k$.
    pub loadings: Vec<[T; 2]>,
    pub idiosyncratic: [Y; 2],
    pub risk_free_rate: T,
    pub dividend_yields: [T; 2],
    /// Exact `(sigma1, sigma2, rho)` and constructed field witness cached by
    /// [`Self::bivariate_black_scholes`] to compute Gaussian moments and characteristic exponents
    /// without `sqrt(1 - rho^2)`-then-square `Dual2` cancellation near $|\rho| \to 1$.
    exact_bs_params: Option<ExactBsCache<T, Z, Y>>,
}

impl<T: Real, Z: LevyModel<T> + PartialEq, Y: LevyModel<T> + PartialEq> PartialEq
    for FactorLevyProcess2D<T, Z, Y>
{
    fn eq(&self, other: &Self) -> bool {
        self.factors == other.factors
            && self.loadings == other.loadings
            && self.idiosyncratic == other.idiosyncratic
            && self.risk_free_rate == other.risk_free_rate
            && self.dividend_yields == other.dividend_yields
    }
}

impl<T: Real> FactorLevyProcess2D<T, BlackScholesLevy<T>, BlackScholesLevy<T>> {
    /// Exact bivariate Black–Scholes factor representation via Cholesky decomposition,
    /// smooth across all $\rho \in (-1, 1)$ including $\rho = 0$.
    pub fn bivariate_black_scholes(
        sigma1: T,
        sigma2: T,
        rho: T,
        risk_free_rate: T,
        dividend_yields: [T; 2],
    ) -> Result<Self, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [
                sigma1,
                sigma2,
                rho,
                risk_free_rate,
                dividend_yields[0],
                dividend_yields[1],
            ]
            .iter()
            .any(|x| !x.all_lanes_finite())
                || sigma1.val() < 0.0
                || sigma2.val() < 0.0
                || rho.val().abs() > 1.0
            {
                return Err(QlError::InvalidArgument(
                    "invalid bivariate Black-Scholes parameters",
                ));
            }
            if rho.val().abs() == 1.0 && rho.has_nonzero_derivative_lanes() {
                return Err(QlError::InvalidArgument(
                    "correlation derivatives are undefined at |rho| == 1",
                ));
            }
            let f_sigma = T::one();
            let a0 = sigma1;
            let a1 = rho * sigma2;
            let y0_sigma = T::zero();
            let y1_sigma = if rho.val().abs() == 1.0 {
                T::zero()
            } else {
                sigma2 * ((T::one() - rho) * (T::one() + rho)).sqrt()
            };
            let model = Self {
                factors: vec![BlackScholesLevy { sigma: f_sigma }],
                loadings: vec![[a0, a1]],
                idiosyncratic: [
                    BlackScholesLevy { sigma: y0_sigma },
                    BlackScholesLevy { sigma: y1_sigma },
                ],
                risk_free_rate,
                dividend_yields,
                exact_bs_params: Some(ExactBsCache {
                    params: [sigma1, sigma2, rho],
                    witness: [f_sigma, a0, a1, y0_sigma, y1_sigma],
                    factor_sigma: |z| z.sigma,
                    idio_sigma: |y| y.sigma,
                }),
            };
            model.validate()?;
            Ok(model)
        })
    }
}

impl<T: Real, Z: LevyModel<T>, Y: LevyModel<T>> FactorLevyProcess2D<T, Z, Y> {
    /// Construct and validate a 2D factor Lévy process.
    pub fn new(
        factors: Vec<Z>,
        loadings: Vec<[T; 2]>,
        idiosyncratic: [Y; 2],
        risk_free_rate: T,
        dividend_yields: [T; 2],
    ) -> Result<Self, QlError> {
        let model = Self {
            factors,
            loadings,
            idiosyncratic,
            risk_free_rate,
            dividend_yields,
            exact_bs_params: None,
        };
        model.validate()?;
        Ok(model)
    }

    /// Return cached `(sigma1, sigma2, rho)` only when all public factor/loading/idiosyncratic
    /// fields exactly match the constructed primal bits and AD lanes/nodes.
    #[inline]
    pub(super) fn exact_bs_params(&self) -> Option<(T, T, T)> {
        let cache = self.exact_bs_params.as_ref()?;
        if self.factors.len() != 1 || self.loadings.len() != 1 {
            return None;
        }
        let current = [
            (cache.factor_sigma)(&self.factors[0]),
            self.loadings[0][0],
            self.loadings[0][1],
            (cache.idio_sigma)(&self.idiosyncratic[0]),
            (cache.idio_sigma)(&self.idiosyncratic[1]),
        ];
        let consistent = current
            .into_iter()
            .zip(cache.witness)
            .all(|(cur, wit)| exact_scalar_witness_match(cur, wit));
        consistent.then_some((cache.params[0], cache.params[1], cache.params[2]))
    }

    /// Convenience constructor for a single common systematic factor $Z_1$.
    pub fn single_factor(
        factor: Z,
        loadings: [T; 2],
        idiosyncratic: [Y; 2],
        risk_free_rate: T,
        dividend_yields: [T; 2],
    ) -> Result<Self, QlError> {
        Self::new(
            vec![factor],
            vec![loadings],
            idiosyncratic,
            risk_free_rate,
            dividend_yields,
        )
    }

    /// Validate process parameters, finiteness, and exact martingale strip membership.
    pub fn validate(&self) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.factors.len() != self.loadings.len() {
                return Err(QlError::InvalidArgument(
                    "factors and loadings length mismatch",
                ));
            }
            if !self.risk_free_rate.all_lanes_finite()
                || self.dividend_yields.iter().any(|q| !q.all_lanes_finite())
                || self
                    .loadings
                    .iter()
                    .any(|a| !a[0].all_lanes_finite() || !a[1].all_lanes_finite())
            {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D factor Levy parameters",
                ));
            }
            for y in &self.idiosyncratic {
                require_moment_finite(y, 1.0, "idiosyncratic Levy process lacks stock moment")?;
                require_moment_finite(y, 0.0, "invalid idiosyncratic Levy process")?;
            }
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                require_moment_finite(z, 0.0, "invalid factor Levy process")?;
                require_moment_finite(
                    z,
                    a[0].val(),
                    "asset-1 factor loading outside factor moment strip",
                )?;
                require_moment_finite(
                    z,
                    a[1].val(),
                    "asset-2 factor loading outside factor moment strip",
                )?;
            }
            let [mu1, mu2] = self.drifts_unchecked(ExponentBasis::Raw);
            if !mu1.all_lanes_finite() || !mu2.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D risk-neutral drift compensators",
                ));
            }
            Ok(())
        })
    }

    #[inline]
    pub(super) fn pricing_drifts_unchecked(&self) -> [T; 2] {
        self.drifts_unchecked(ExponentBasis::Pricing)
    }

    fn drifts_unchecked(&self, basis: ExponentBasis) -> [T; 2] {
        if let Some((sig1, sig2, _)) = self.exact_bs_params() {
            return [
                self.risk_free_rate - self.dividend_yields[0] - sig1 * sig1 * 0.5,
                self.risk_free_rate - self.dividend_yields[1] - sig2 * sig2 * 0.5,
            ];
        }
        let mut mu1 = self.risk_free_rate - self.dividend_yields[0]
            + basis.compensator(&self.idiosyncratic[0]);
        let mut mu2 = self.risk_free_rate - self.dividend_yields[1]
            + basis.compensator(&self.idiosyncratic[1]);
        for (z, a) in self.factors.iter().zip(&self.loadings) {
            mu1 -= basis.factor_moment(z, a[0]);
            mu2 -= basis.factor_moment(z, a[1]);
        }
        [mu1, mu2]
    }

    /// Exact risk-neutral drifts $[\mu_1, \mu_2]$ ensuring $\mathbb{E}[e^{X_j(T)}] = e^{(r-q_j)T}$.
    pub fn risk_neutral_drifts(&self) -> Result<[T; 2], QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            Ok(self.drifts_unchecked(ExponentBasis::Raw))
        })
    }

    /// Certify that contour shift $(\epsilon_1, \epsilon_2)$ lies strictly inside the open
    /// exponential-moment strip of both idiosyncratic processes and every systematic factor.
    pub fn validate_strip(&self, eps1: f64, eps2: f64) -> Result<(), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !eps1.is_finite() || !eps2.is_finite() {
                return Err(QlError::InvalidArgument("non-finite damping contour"));
            }
            require_moment_finite(
                &self.idiosyncratic[0],
                -eps1,
                "eps1 violates asset-1 idiosyncratic exponential-moment strip",
            )?;
            require_moment_finite(
                &self.idiosyncratic[1],
                -eps2,
                "eps2 violates asset-2 idiosyncratic exponential-moment strip",
            )?;
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                let beta_k = -(a[0].val() * eps1 + a[1].val() * eps2);
                require_moment_finite(
                    z,
                    beta_k,
                    "damping contour violates factor exponential-moment strip",
                )?;
            }
            Ok(())
        })
    }

    /// Exact marginal cumulants $(c_1, c_2, c_4)$ of both assets at expiry $T$.
    pub fn marginal_cumulants(&self, expiry: T) -> Result<[MarginalCumulants<T>; 2], QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry for 2D cumulants"));
            }
            let from_vol =
                |sigma: T| loaded_cumulants(&BlackScholesLevy { sigma }, T::one(), expiry);
            let mut moments = if let Some((x, y, _)) = self.exact_bs_params() {
                [from_vol(x), from_vol(y)]
            } else {
                let mut a = loaded_cumulants(&self.idiosyncratic[0], T::one(), expiry);
                let mut b = loaded_cumulants(&self.idiosyncratic[1], T::one(), expiry);
                for (z, &[u, v]) in self.factors.iter().zip(&self.loadings) {
                    a.add(loaded_cumulants(z, u, expiry));
                    b.add(loaded_cumulants(z, v, expiry));
                }
                [a, b]
            };
            for (m, q) in moments.iter_mut().zip(self.dividend_yields) {
                m.c1 += (self.risk_free_rate - q) * expiry;
            }
            Ok([moments[0].checked()?, moments[1].checked()?])
        })
    }

    /// Exact log-return covariance triplet $(\Sigma_{11}, \Sigma_{12}, \Sigma_{22})$ at expiry $T$.
    pub fn covariance(&self, expiry: T) -> Result<(T, T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry for 2D covariance"));
            }
            if let Some((sig1, sig2, rho)) = self.exact_bs_params() {
                return Ok((
                    finite_covariance(FactorVariance(sig1, sig1).covariance(
                        T::one(),
                        T::one(),
                        expiry,
                    ))?,
                    finite_covariance(FactorVariance(sig1, sig2).covariance(
                        rho,
                        T::one(),
                        expiry,
                    ))?,
                    finite_covariance(FactorVariance(sig2, sig2).covariance(
                        T::one(),
                        T::one(),
                        expiry,
                    ))?,
                ));
            }
            let mut s11 =
                FactorVariance::of(&self.idiosyncratic[0]).covariance(T::one(), T::one(), expiry);
            let mut s22 =
                FactorVariance::of(&self.idiosyncratic[1]).covariance(T::one(), T::one(), expiry);
            let mut s12 = T::zero();
            for (z, &[x, y]) in self.factors.iter().zip(&self.loadings) {
                let var = FactorVariance::of(z);
                s11 += var.covariance(x, x, expiry);
                s22 += var.covariance(y, y, expiry);
                s12 += var.covariance(x, y, expiry);
            }
            Ok((
                finite_covariance(s11)?,
                finite_covariance(s12)?,
                finite_covariance(s22)?,
            ))
        })
    }

    /// Cancellation-free Gaussian covariance triplet `(s11, s12, s22)` together with exact
    /// conditional moments and singular covariance gap for pure-Gaussian models.
    pub(super) fn gaussian_cov_and_singular_gap(
        &self,
        expiry: T,
    ) -> (T, T, T, GaussianSingularGap<T>) {
        if let Some((sig1, sig2, rho)) = self.exact_bs_params() {
            return gaussian_spread::gaussian_cov_and_singular_gap_bs(sig1, sig2, rho, expiry);
        }
        gaussian_spread::gaussian_cov_and_singular_gap_from_innovations(
            &self.factors,
            &self.loadings,
            &self.idiosyncratic,
            expiry,
        )
    }

    /// Exact time-invariant linear correlation $\operatorname{Corr}(X_1(T), X_2(T))$.
    pub fn correlation(&self) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if let Some((x, y, rho)) = self.exact_bs_params()
                && x.val() > 0.
                && y.val() > 0.
            {
                return Ok(rho);
            }
            let mut terms = Vec::with_capacity(self.factors.len() + 2);
            terms.push((
                FactorVariance::of(&self.idiosyncratic[0]),
                [T::one(), T::zero()],
            ));
            terms.push((
                FactorVariance::of(&self.idiosyncratic[1]),
                [T::zero(), T::one()],
            ));
            for (z, &a) in self.factors.iter().zip(&self.loadings) {
                terms.push((FactorVariance::of(z), a));
            }
            factor_correlation(&terms)
        })
    }

    /// Exact variance $\operatorname{Var}(X_1(T) - X_2(T))$ of the terminal log-ratio.
    pub fn spread_diff_variance(&self, expiry: T) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry.all_lanes_finite() || expiry.val() < 0.0 {
                return Err(QlError::InvalidArgument("invalid expiry"));
            }
            self.validated_spread_diff_variance(expiry)
        })
    }

    pub(super) fn validated_spread_diff_variance(&self, expiry: T) -> Result<T, QlError> {
        let variance = if let Some((sig1, sig2, rho)) = self.exact_bs_params() {
            let gap = sig1 - sig2;
            if [sig1, sig2, expiry]
                .iter()
                .all(|x| (1e-75..=1e75).contains(&x.val()))
            {
                super::gaussian_log_ratio_variance(gap, sig1 * sig2, rho, expiry)
            } else {
                let one = ScaledJetCoeff::from_f64(1.);
                T::sum_products(&[
                    (one, [gap, gap, T::one(), expiry]),
                    (one * 2., [sig1, sig2, T::one() - rho, expiry]),
                ])
            }
        } else {
            let mut var =
                FactorVariance::of(&self.idiosyncratic[0]).covariance(T::one(), T::one(), expiry)
                    + FactorVariance::of(&self.idiosyncratic[1]).covariance(
                        T::one(),
                        T::one(),
                        expiry,
                    );
            for (z, a) in self.factors.iter().zip(&self.loadings) {
                let one = ScaledJetCoeff::from_f64(1.);
                let FactorVariance(u, v) = FactorVariance::of(z);
                // Even two finite loadings can have an overflowing difference.
                var += T::sum_products(&[
                    (one, [a[0], a[0], u, v, expiry]),
                    (one * (-2.), [a[0], a[1], u, v, expiry]),
                    (one, [a[1], a[1], u, v, expiry]),
                ]);
            }
            var
        };
        if !variance.all_lanes_finite() || variance.val() < 0.0 {
            return Err(QlError::InvalidArgument("invalid log-ratio variance"));
        }
        Ok(variance)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn char_exponent_bs(
        mu: [T; 2],
        s1_sq: T,
        s12_u: T,
        s2_sq: T,
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> (T, T) {
        let re = -eps1 * mu[0] - eps2 * mu[1]
            + (s1_sq * (eps1 * eps1 - u1 * u1)
                + s12_u * (eps1 * eps2 - u1 * u2) * 2.0
                + s2_sq * (eps2 * eps2 - u2 * u2))
                * 0.5;
        let im = u1 * mu[0] + u2 * mu[1]
            - (s1_sq * u1 * eps1 + s12_u * (u1 * eps2 + u2 * eps1) + s2_sq * u2 * eps2);
        (re * expiry, im * expiry)
    }

    #[inline]
    pub(super) fn bs_unit_cov(&self) -> Option<(T, T, T)> {
        self.exact_bs_params()
            .map(|(sig1, sig2, rho)| (sig1 * sig1, rho * sig1 * sig2, sig2 * sig2))
    }

    #[inline]
    pub(super) fn char_exponent_fast(
        &self,
        mu: [T; 2],
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> (T, T) {
        let mut re = -eps1 * mu[0] - eps2 * mu[1];
        let mut im = u1 * mu[0] + u2 * mu[1];
        let (y1r, y1i) = self.idiosyncratic[0].pricing_exponent(u1, -eps1);
        let (y2r, y2i) = self.idiosyncratic[1].pricing_exponent(u2, -eps2);
        re += y1r + y2r;
        im += y1i + y2i;
        for (z, a) in self.factors.iter().zip(&self.loadings) {
            let uk = a[0] * u1 + a[1] * u2;
            let bk = -(a[0] * eps1 + a[1] * eps2);
            let (zr, zi) = z.pricing_exponent(uk, bk);
            re += zr;
            im += zi;
        }
        (re * expiry, im * expiry)
    }

    /// Certified joint characteristic exponent $\ln \Phi_T(u_1 + i\epsilon_1, u_2 + i\epsilon_2)$.
    pub fn joint_char_exponent(
        &self,
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if [u1, u2, eps1, eps2, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || expiry.val() < 0.0
            {
                return Err(QlError::InvalidArgument(
                    "invalid arguments for 2D joint characteristic exponent",
                ));
            }
            self.validate_strip(eps1.val(), eps2.val())?;
            let mu = self.pricing_drifts_unchecked();
            let out = if let Some((s1_sq, s12_u, s2_sq)) = self.bs_unit_cov() {
                Self::char_exponent_bs(mu, s1_sq, s12_u, s2_sq, u1, u2, eps1, eps2, expiry)
            } else {
                self.char_exponent_fast(mu, u1, u2, eps1, eps2, expiry)
            };
            if !out.0.all_lanes_finite() || !out.1.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D characteristic exponent",
                ));
            }
            Ok(out)
        })
    }

    /// Certified joint characteristic function $\Phi_T(u_1 + i\epsilon_1, u_2 + i\epsilon_2)$.
    pub fn joint_char_function(
        &self,
        u1: T,
        u2: T,
        eps1: T,
        eps2: T,
        expiry: T,
    ) -> Result<(T, T), QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (er, ei) = self.joint_char_exponent(u1, u2, eps1, eps2, expiry)?;
            let phi = Cx::new(er, ei).exp();
            if !phi.re.all_lanes_finite() || !phi.im.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite 2D characteristic function",
                ));
            }
            Ok((phi.re, phi.im))
        })
    }
}

/// Contract specification for a spread option with payoff
/// $(w_1 S_1(T) - w_2 S_2(T) - K)_+$ (call) or $(K - w_1 S_1(T) + w_2 S_2(T))_+$ (put).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadOptionSpec<T: Real = f64> {
    pub spot1: T,
    pub spot2: T,
    pub weight1: T,
    pub weight2: T,
    pub strike: T,
    pub expiry: T,
    pub option_type: OptionType,
}

impl<T: Real> SpreadOptionSpec<T> {
    pub(super) fn map_real<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SpreadOptionSpec<U> {
        SpreadOptionSpec {
            spot1: f(self.spot1),
            spot2: f(self.spot2),
            weight1: f(self.weight1),
            weight2: f(self.weight2),
            strike: f(self.strike),
            expiry: f(self.expiry),
            option_type: self.option_type,
        }
    }

    pub(super) fn prepaid_legs(&self, rate: T, div: [T; 2], expiry: T) -> [T; 3] {
        [
            crate::fft::discount(div[0], expiry)(self.weight1 * self.spot1),
            crate::fft::discount(div[1], expiry)(self.weight2 * self.spot2),
            crate::fft::discount(rate, expiry)(self.strike),
        ]
    }

    pub(super) fn validate(&self, require_positive_strike: bool) -> Result<(), QlError> {
        if [
            self.spot1,
            self.spot2,
            self.weight1,
            self.weight2,
            self.strike,
            self.expiry,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || self.spot1.val() <= 0.0
            || self.spot2.val() <= 0.0
            || self.weight1.val() <= 0.0
            || self.weight2.val() <= 0.0
            || self.expiry.val() < 0.0
            || (require_positive_strike && self.strike.val() <= 0.0)
            || (!require_positive_strike && self.strike.val() < 0.0)
        {
            return Err(QlError::InvalidArgument("invalid spread option inputs"));
        }
        Ok(())
    }
}

/// Configuration for the 2D graded Gauss–Legendre Hurd–Zhou evaluator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HurdZhouQuadConfig {
    /// Imaginary damping shift $\epsilon_1$ (requires $\epsilon_1 + \epsilon_2 < -1$).
    pub eps1: f64,
    /// Imaginary damping shift $\epsilon_2$ (requires $\epsilon_2 > 0$).
    pub eps2: f64,
    /// Minimum number of 16-point Gauss–Legendre panels per half-axis.
    pub min_panels: usize,
    /// Maximum number of 16-point Gauss–Legendre panels per half-axis.
    pub max_panels: usize,
    /// Relative envelope truncation tolerance along each frequency ray.
    pub tail_tol: f64,
}

impl Default for HurdZhouQuadConfig {
    fn default() -> Self {
        Self {
            eps1: -3.0,
            eps2: 1.0,
            min_panels: 4,
            max_panels: 32,
            tail_tol: 1e-14,
        }
    }
}

impl HurdZhouQuadConfig {
    pub(super) fn validate(&self) -> Result<(), QlError> {
        validate_hurd_zhou_contour(self.eps1, self.eps2)?;
        if self.min_panels == 0
            || self.max_panels < self.min_panels
            || self.max_panels > 128
            || !self.tail_tol.is_finite()
            || self.tail_tol <= 0.0
            || self.tail_tol >= 1e-2
        {
            return Err(QlError::InvalidArgument(
                "invalid Hurd-Zhou quadrature configuration",
            ));
        }
        Ok(())
    }
}

/// Configuration for the $O(N^2 \log N)$ 2D radix-2 FFT Hurd–Zhou grid engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HurdZhouFftConfig {
    pub eps1: f64,
    pub eps2: f64,
    /// Power of two $p \in [5, 10]$ setting grid size $N = 2^p$.
    pub fft_power_of_two: usize,
    /// Half-width $\bar{u} > 0$ of the centered frequency domain $[-\bar{u}, \bar{u})^2$.
    pub u_max: f64,
    /// Log-spot-ratio grid center $[x_{1,c}, x_{2,c}]$.
    pub center_x: [f64; 2],
    /// Optional spatial log-spot-ratio step $\Delta x > 0$. When `None`, uses standard radix-2
    /// FFT spacing $\Delta x = \pi / \bar{u}$; when `Some(dx)`, decouples frequency and spatial
    /// resolution via $O(N^2 \log N)$ 2D radix-2 fractional (Chirp-Z) FFT.
    pub dx: Option<f64>,
}

impl Default for HurdZhouFftConfig {
    fn default() -> Self {
        Self {
            eps1: -3.0,
            eps2: 1.0,
            fft_power_of_two: 8,
            u_max: 40.0,
            center_x: [0.0, 0.0],
            dx: None,
        }
    }
}

impl HurdZhouFftConfig {
    pub(super) fn validate(&self) -> Result<(), QlError> {
        validate_hurd_zhou_contour(self.eps1, self.eps2)?;
        if !(5..=10).contains(&self.fft_power_of_two)
            || !self.u_max.is_finite()
            || self.u_max <= 0.0
            || self.center_x.iter().any(|c| !c.is_finite())
            || self.dx.is_some_and(|dx| !dx.is_finite() || dx <= 0.0)
        {
            return Err(QlError::InvalidArgument(
                "invalid Hurd-Zhou 2D FFT grid configuration",
            ));
        }
        Ok(())
    }
}

/// 2D interpolation scheme for [`HurdZhouFftGrid`] lookups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridInterpolation {
    Bilinear,
    Bicubic,
}

/// Precomputed 2D Hurd–Zhou FFT spread-option surface over log-spot-ratios
/// $(x_1, x_2) = (\ln(w_1 S_1 / K), \ln(w_2 S_2 / K))$.
#[derive(Clone, Debug, PartialEq)]
pub struct HurdZhouFftGrid<T: Real = f64> {
    pub x1_min: f64,
    pub x2_min: f64,
    pub dx: f64,
    pub n: usize,
    pub eps1: f64,
    pub eps2: f64,
    pub expiry: T,
    pub risk_free_rate: T,
    pub dividend_yields: [T; 2],
    pub(super) damped_surface: Vec<T>,
}

#[inline]
fn lagrange_cubic_1d<T: Real>(y0: T, y1: T, y2: T, y3: T, t: T) -> T {
    let tm1 = t - 1.0;
    let tm2 = t - 2.0;
    let tp1 = t + 1.0;
    let l0 = -t * tm1 * tm2 / 6.0;
    let l1 = tp1 * tm1 * tm2 * 0.5;
    let l2 = -tp1 * t * tm2 * 0.5;
    let l3 = tp1 * t * tm1 / 6.0;
    l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3
}

impl<T: Real> HurdZhouFftGrid<T> {
    fn validate_shape(&self) -> Result<(), QlError> {
        if self.n.checked_mul(self.n) != Some(self.damped_surface.len()) {
            return Err(QlError::InvalidArgument("inconsistent FFT grid dimensions"));
        }
        Ok(())
    }

    /// Undamped unit-strike call value $\mathbb{E}[(e^{x_1 + X_1} - e^{x_2 + X_2} - 1)_+]$
    /// at grid index $(m_1, m_2)$.
    pub fn unit_call_at_node(&self, m1: usize, m2: usize) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_shape()?;
            if m1 >= self.n || m2 >= self.n {
                return Err(QlError::InvalidArgument("FFT grid index out of bounds"));
            }
            let x1 = self.x1_min + m1 as f64 * self.dx;
            let x2 = self.x2_min + m2 as f64 * self.dx;
            let undamp = (-self.eps1 * x1 - self.eps2 * x2).exp();
            let val = self.damped_surface[m1 * self.n + m2] * undamp;
            if !val.all_lanes_finite() {
                return Err(QlError::InvalidArgument("non-finite undamped FFT node"));
            }
            Ok(val)
        })
    }

    /// Interpolate the undamped unit-strike spread call at $(x_1, x_2)$.
    pub fn interpolate_unit_call(
        &self,
        x1: T,
        x2: T,
        method: GridInterpolation,
    ) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate_shape()?;
            if !x1.all_lanes_finite() || !x2.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite log-spot-ratio lookup coordinates",
                ));
            }
            let u1 = (x1 - self.x1_min) / self.dx;
            let u2 = (x2 - self.x2_min) / self.dx;
            let (lo, hi) = match method {
                GridInterpolation::Bilinear => (0.0, (self.n - 1) as f64),
                GridInterpolation::Bicubic => (1.0, (self.n - 2) as f64),
            };
            if u1.val() < lo || u1.val() > hi || u2.val() < lo || u2.val() > hi {
                return Err(QlError::InvalidArgument(
                    "log-spot ratio outside Hurd-Zhou FFT interpolation stencil",
                ));
            }
            let out = match method {
                GridInterpolation::Bilinear => {
                    let i1 = (u1.val().floor() as usize).min(self.n - 2);
                    let i2 = (u2.val().floor() as usize).min(self.n - 2);
                    let t1 = u1 - i1 as f64;
                    let t2 = u2 - i2 as f64;
                    let c00 = self.unit_call_at_node(i1, i2)?;
                    let c01 = self.unit_call_at_node(i1, i2 + 1)?;
                    let c10 = self.unit_call_at_node(i1 + 1, i2)?;
                    let c11 = self.unit_call_at_node(i1 + 1, i2 + 1)?;
                    let r0 = c00 + (c01 - c00) * t2;
                    let r1 = c10 + (c11 - c10) * t2;
                    r0 + (r1 - r0) * t1
                }
                GridInterpolation::Bicubic => {
                    let i1 = (u1.val().floor() as usize).clamp(1, self.n - 3);
                    let i2 = (u2.val().floor() as usize).clamp(1, self.n - 3);
                    let t1 = u1 - i1 as f64;
                    let t2 = u2 - i2 as f64;
                    let mut rows = [T::zero(); 4];
                    for (r_idx, row_slot) in rows.iter_mut().enumerate() {
                        let m1 = i1 + r_idx - 1;
                        let y0 = self.unit_call_at_node(m1, i2 - 1)?;
                        let y1 = self.unit_call_at_node(m1, i2)?;
                        let y2 = self.unit_call_at_node(m1, i2 + 1)?;
                        let y3 = self.unit_call_at_node(m1, i2 + 2)?;
                        *row_slot = lagrange_cubic_1d(y0, y1, y2, y3, t2);
                    }
                    lagrange_cubic_1d(rows[0], rows[1], rows[2], rows[3], t1)
                }
            };
            if !out.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite Hurd-Zhou FFT interpolated call",
                ));
            }
            Ok(out)
        })
    }

    /// Price any spread call or put from this precomputed 2D FFT surface.
    pub fn price_spread(
        &self,
        spec: &SpreadOptionSpec<T>,
        method: GridInterpolation,
    ) -> Result<T, QlError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            spec.validate(true)?;
            if (spec.expiry.val() - self.expiry.val()).abs() > 1e-12 {
                return Err(QlError::InvalidArgument(
                    "spread expiry does not match precomputed FFT grid expiry",
                ));
            }
            let x1 = ql_math::scaled_math::log_ratio(spec.weight1 * spec.spot1, spec.strike);
            let x2 = ql_math::scaled_math::log_ratio(spec.weight2 * spec.spot2, spec.strike);
            let unit_call = self.interpolate_unit_call(x1, x2, method)?;
            let legs = spec.prepaid_legs(self.risk_free_rate, self.dividend_yields, self.expiry);
            apply_spread_parity(legs[2] * unit_call, spec.option_type, legs)
        })
    }
}
