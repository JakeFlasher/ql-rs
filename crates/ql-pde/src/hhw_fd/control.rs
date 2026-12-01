//! European Heston control for HHW finite-difference prices.
use super::{
    HhwDynamics, HhwExercise, HhwFdConfig, HhwFdValue, HhwOption, curve_df, price_hhw_option,
    price_hhw_strike_strip,
};
use crate::PdeError;
use ql_curves::YieldTermStructure;
use ql_models::{CosHestonEngine, HestonParams};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwControlledValue {
    /// Uncorrected rollback, including all spatial and calendar Greeks.
    pub raw: HhwFdValue,
    /// European deterministic-rate Heston reference minus its FD price.
    pub correction: f64,
    pub price: f64,
}

fn reference(
    m: &HhwDynamics,
    option: &HhwOption<'_>,
    strikes: &[f64],
    dr: f64,
    dq: f64,
) -> Result<Vec<f64>, PdeError> {
    let t = option.expiry;
    let s = m.spot * dq;
    let kpv = |k: f64| k * dr;
    let err = PdeError::SolverFailed("unresolved European Heston control");
    if !s.is_finite() || s <= 0. || strikes.iter().any(|&k| !kpv(k).is_finite() || kpv(k) <= 0.) {
        return Err(err);
    }
    if m.vol_of_vol == 0. || (m.v0 == 0. && (m.kappa == 0. || m.theta == 0.)) {
        // Integrated deterministic variance: T [v0 phi1(kT) + theta (1-phi1(kT))].
        // Form both nonnegative weights without subtracting near-equal numbers.
        let x = m.kappa * t;
        let b = super::decay_integral(m.kappa, t);
        let complement = if x < 1e-4 {
            t * (x * (0.5 + x * (-1. / 6. + x / 24.)))
        } else {
            t - b
        };
        let sd = (m.v0 * b + m.theta * complement).sqrt();
        if !sd.is_finite() {
            return Err(err);
        }
        return Ok(strikes
            .iter()
            .map(|&k| {
                let k = kpv(k);
                if s == k {
                    s * ql_math::erf(sd * std::f64::consts::FRAC_1_SQRT_2 / 2.)
                } else {
                    ql_vol::black76_undiscounted(s, k, sd, 1., option.is_call)
                }
            })
            .collect());
    }
    let params = HestonParams {
        v0: m.v0,
        kappa: m.kappa,
        theta: m.theta,
        sigma_v: m.vol_of_vol,
        rho: m.rho_sv,
    };
    let r = -dr.ln() / t;
    let q = -dq.ln() / t;
    let mut prev: Option<Vec<f64>> = None;
    // Vary both truncation width and Fourier resolution. This is a numerical
    // convergence check, not a rigorous error certificate.
    for (n, l) in [
        (256, 14.),
        (512, 18.),
        (1024, 24.),
        (2048, 30.),
        (4096, 38.),
        (8192, 46.),
    ] {
        let values = CosHestonEngine {
            n_terms: n,
            l_trunc: l,
        }
        .price_strikes(&params, m.spot, r, q, t, strikes, option.is_call);
        if let Some(p) = prev.as_ref()
            && values.iter().zip(p).zip(strikes).all(|((&v, &old), &k)| {
                let k = kpv(k);
                let max = if option.is_call { s } else { k };
                let intrinsic = if option.is_call { s - k } else { k - s };
                v.is_finite()
                    && v >= 0.
                    && v <= max
                    && v >= intrinsic - 64. * f64::EPSILON * max
                    && (v - old).abs() <= 1e-10 * max
            })
        {
            return Ok(values);
        }
        prev = Some(values);
    }
    Err(err)
}

fn correct(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    strikes: &[f64],
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
    raw: Vec<HhwFdValue>,
) -> Result<Vec<HhwControlledValue>, PdeError> {
    if option.expiry == 0. {
        return Ok(raw
            .into_iter()
            .map(|v| HhwControlledValue {
                raw: v,
                correction: 0.,
                price: v.price,
            })
            .collect());
    }
    let analytic = reference(
        m,
        option,
        strikes,
        curve_df(risk_free, option.expiry)?,
        curve_df(dividend, option.expiry)?,
    )?;
    let euro = HhwOption {
        exercise: HhwExercise::European,
        dividends: &[],
        ..*option
    };
    let fd = if m.rate_vol == 0.
        && matches!(option.exercise, HhwExercise::European)
        && option.dividends.is_empty()
    {
        &raw
    } else {
        &price_hhw_strike_strip(
            &HhwDynamics { rate_vol: 0., ..*m },
            cfg,
            &euro,
            strikes,
            risk_free,
            dividend,
        )?
    };
    raw.iter()
        .zip(fd)
        .zip(analytic)
        .map(|((&raw, fd), value)| {
            let correction = value - fd.price;
            // Preserve the reference when the two computed quantities cancel exactly.
            let price = if raw.price == fd.price {
                value
            } else {
                raw.price + correction
            };
            if !price.is_finite() || price < 0. {
                return Err(PdeError::SolverFailed("invalid control-corrected price"));
            }
            Ok(HhwControlledValue {
                raw,
                correction,
                price,
            })
        })
        .collect()
}

/// Correct only the price. The European control has the target's strike,
/// expiry and option type, but no cash dividends or early exercise.
pub fn price_hhw_controlled_option(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
) -> Result<HhwControlledValue, PdeError> {
    let v = price_hhw_option(m, cfg, option, risk_free, dividend)?;
    Ok(correct(
        m,
        cfg,
        option,
        &[option.strike],
        risk_free,
        dividend,
        vec![v],
    )?
    .remove(0))
}

/// One shared target surface and at most one additional shared control surface.
/// As for the raw strike strip, fixed cash dividends preclude strike scaling.
pub fn price_hhw_controlled_strip(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    strikes: &[f64],
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
) -> Result<Vec<HhwControlledValue>, PdeError> {
    let v = price_hhw_strike_strip(m, cfg, option, strikes, risk_free, dividend)?;
    correct(m, cfg, option, strikes, risk_free, dividend, v)
}
