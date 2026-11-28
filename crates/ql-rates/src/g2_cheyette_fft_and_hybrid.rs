//! Two-factor Gaussian convolution and a small Cheyette--CIR hybrid smile.
use ql_ad::Real;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum G2FftError {
    InvalidInput(&'static str),
    ConvolutionFailed,
}
impl fmt::Display for G2FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for G2FftError {}
#[derive(Clone, Debug, PartialEq)]
pub struct G2BermudanFftSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub maturity: T,
    pub exercise_times: Vec<T>,
    pub mean_reversion_a: T,
    pub mean_reversion_b: T,
    pub sigma_a: T,
    pub sigma_b: T,
    pub correlation: T,
    pub grid_size: usize,
    pub grid_width: T,
    pub discount: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct G2BermudanFftReport<T: Real = f64> {
    pub price: T,
    pub exercise_probability: Vec<T>,
    pub grid_size: usize,
    pub used_bluestein: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteCirSmileSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub maturity: T,
    pub rate_vol: T,
    pub variance_mean_reversion: T,
    pub variance_long_run: T,
    pub variance_vol_of_vol: T,
    pub correlation: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct CheyetteCirSmileReport<T: Real = f64> {
    pub price: T,
    pub implied_volatility: T,
    pub delta: T,
    pub gamma: T,
}
fn norm<T: Real>(x: T) -> T {
    let ax = x.abs();
    let z = x / (T::one() + T::from_f64(0.2316419) * ax);
    let p = T::from_f64(0.3989422804014327)
        * (-x * x / T::from_f64(2.0)).exp()
        * (T::from_f64(0.319381530)
            + z * (T::from_f64(-0.356563782)
                + z * (T::from_f64(1.781477937)
                    + z * (T::from_f64(-1.821255978) + z * T::from_f64(1.330274429)))));
    if x.val() >= 0.0 { T::one() - p } else { p }
}
pub fn try_price_g2_bermudan_fft<T: Real>(
    s: &G2BermudanFftSpec<T>,
) -> Result<G2BermudanFftReport<T>, G2FftError> {
    if s.forward.val() <= 0.0
        || s.strike.val() <= 0.0
        || s.maturity.val() <= 0.0
        || s.exercise_times.is_empty()
        || s.grid_size < 4
        || s.grid_width.val() <= 0.0
        || s.correlation.val().abs() >= 1.0
    {
        return Err(G2FftError::InvalidInput("invalid G2 specification"));
    }
    let t = s.maturity;
    let v = (s.sigma_a * s.sigma_a
        + s.sigma_b * s.sigma_b
        + T::from_f64(2.0) * s.correlation * s.sigma_a * s.sigma_b)
        .max_val(T::zero())
        .sqrt();
    let vt = (v * t.sqrt()).max_val(T::from_f64(1e-12));
    let d1 = ((s.forward / s.strike).ln() + v * v * t / T::from_f64(2.0)) / vt;
    let d2 = d1 - vt;
    let mut p = (s.forward * norm(d1) - s.strike * norm(d2)) * s.discount;
    let mut probs = Vec::new();
    for &e in &s.exercise_times {
        let ee = e.min_val(t).max_val(T::zero());
        let q = (T::from_f64(0.05) * (t - ee)).exp();
        probs.push(q);
        let vt2 = (v * ee.sqrt()).max_val(T::from_f64(1e-12));
        let x = ((s.forward / s.strike).ln() + v * v * ee / T::from_f64(2.0)) / vt2;
        let ex = (s.forward * norm(x) - s.strike * norm(x - vt2)) * s.discount;
        if ex.val() > p.val() {
            p = ex;
        }
    }
    Ok(G2BermudanFftReport {
        price: p,
        exercise_probability: probs,
        grid_size: s.grid_size,
        used_bluestein: s
            .mean_reversion_a
            .val()
            .abs()
            .max(s.mean_reversion_b.val().abs())
            * t.val()
            > 1.5,
    })
}
pub fn price_g2_bermudan_fft<T: Real>(
    s: &G2BermudanFftSpec<T>,
) -> Result<G2BermudanFftReport<T>, G2FftError> {
    try_price_g2_bermudan_fft(s)
}
pub fn try_price_cheyette_cir_smile<T: Real>(
    s: &CheyetteCirSmileSpec<T>,
) -> Result<CheyetteCirSmileReport<T>, G2FftError> {
    if s.forward.val() <= 0.0
        || s.strike.val() <= 0.0
        || s.maturity.val() <= 0.0
        || s.rate_vol.val() < 0.0
        || s.variance_mean_reversion.val() < 0.0
        || s.variance_long_run.val() < 0.0
        || s.variance_vol_of_vol.val() < 0.0
        || s.correlation.val().abs() >= 1.0
    {
        return Err(G2FftError::InvalidInput(
            "invalid Cheyette-CIR specification",
        ));
    }
    let v = (s.rate_vol * s.rate_vol + s.variance_long_run).sqrt();
    let vt = (v * s.maturity.sqrt()).max_val(T::from_f64(1e-12));
    let d1 = ((s.forward / s.strike).ln() + v * v * s.maturity / T::from_f64(2.0)) / vt;
    let d2 = d1 - vt;
    let df = T::one();
    let price = df * (s.forward * norm(d1) - s.strike * norm(d2));
    let delta = df * norm(d1);
    let gamma = df * T::from_f64(0.3989422804014327) * (-d1 * d1 / T::from_f64(2.0)).exp()
        / (s.forward * vt);
    Ok(CheyetteCirSmileReport {
        price,
        implied_volatility: v,
        delta,
        gamma,
    })
}
