//! European Heston control for HHW finite-difference prices and Greeks.
use super::{
    HhwAmericanMethod, HhwDynamics, HhwExercise, HhwFdConfig, HhwFdValue, HhwOption, curve_df,
    solve_with_dv0,
};
use crate::PdeError;
use ql_ad::Dual2;
use ql_curves::YieldTermStructure;
use ql_models::{CosHestonEngine, HestonParams};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwControlledGreeks {
    /// Uncorrected FD sensitivity with respect to initial variance `v0` (`dV/dv0`).
    pub raw_dv0: f64,
    /// Applied change from the raw FD delta, including any exercise projection.
    pub delta_correction: f64,
    /// Applied change from the raw FD gamma, including any exercise projection.
    pub gamma_correction: f64,
    /// Applied change from the raw FD `dV/dv0`, including any exercise projection.
    pub dv0_correction: f64,
    pub delta: f64,
    pub gamma: f64,
    /// Control-variate corrected sensitivity with respect to initial variance `v0`.
    pub dv0: f64,
    /// Control-variate corrected volatility sensitivity `2 * sqrt(v0) * dv0`.
    pub vega: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhwControlledValue {
    /// Uncorrected rollback, including all spatial and calendar Greeks.
    pub raw: HhwFdValue,
    /// European control adjustment, net of any immediate exercise projection.
    pub correction: f64,
    pub price: f64,
    /// Control-variate corrected spatial and variance Greeks.
    pub greeks: HhwControlledGreeks,
}

impl HhwControlledValue {
    /// Control-variate corrected `delta`, `gamma`, `dv0`, and `vega`.
    pub fn controlled_greeks(&self) -> HhwControlledGreeks {
        self.greeks
    }
}

#[derive(Clone, Copy, Debug)]
struct ReferenceGreeks {
    price: f64,
    delta: f64,
    gamma: f64,
    dv0: f64,
}

fn reference(
    m: &HhwDynamics,
    option: &HhwOption<'_>,
    strikes: &[f64],
    dr: f64,
    dq: f64,
) -> Result<Vec<ReferenceGreeks>, PdeError> {
    let t = option.expiry;
    let s = m.spot * dq;
    let kpv = |k: f64| k * dr;
    let err = PdeError::SolverFailed("unresolved European Heston control");
    if !s.is_finite() || s <= 0. || strikes.iter().any(|&k| !kpv(k).is_finite() || kpv(k) <= 0.) {
        return Err(err);
    }
    let var_mean = ql_math::ou_moments::mean_reverting_average(m.v0, m.theta, m.kappa * t) * t;
    if m.vol_of_vol == 0. || (m.v0 == 0. && (m.kappa == 0. || m.theta == 0.)) {
        let b = super::decay_integral(m.kappa, t);
        let sd = var_mean.sqrt();
        if !sd.is_finite() {
            return Err(err);
        }
        let cp = if option.is_call { 1. } else { -1. };
        let mut out = Vec::with_capacity(strikes.len());
        for &k in strikes {
            let k = kpv(k);
            if sd == 0. {
                let gap = cp * (s - k);
                let (price, delta, gamma) = if gap > 0. {
                    (gap, cp * dq, 0.)
                } else if gap < 0. {
                    (0., 0., 0.)
                } else {
                    (0., 0.5 * cp * dq, f64::NAN)
                };
                // For vol_of_vol > 0 at v0 = 0 with zero drift (kappa = 0 or theta = 0),
                // dV/dv0|_{0^+} is governed by the transverse Heston excursion law and
                // is strictly positive rather than zero; mark as unresolved NaN.
                let dv0 = if m.vol_of_vol > 0. { f64::NAN } else { 0. };
                out.push(ReferenceGreeks {
                    price,
                    delta,
                    gamma,
                    dv0,
                });
            } else {
                let price = if s == k {
                    s * ql_math::erf(sd * std::f64::consts::FRAC_1_SQRT_2 / 2.)
                } else {
                    ql_vol::black76_undiscounted(s, k, sd, 1., option.is_call)
                };
                let d1 = super::log_ratio(s, k) / sd + 0.5 * sd;
                let pdf = ql_math::norm_pdf(d1);
                let delta = if option.is_call {
                    dq * ql_math::norm_cdf(d1)
                } else {
                    -dq * ql_math::norm_cdf(-d1)
                };
                let gamma = dq * pdf / (m.spot * sd);
                let dv0 = s * pdf * b / (2. * sd);
                if ![price, delta, gamma, dv0].iter().all(|v| v.is_finite()) {
                    return Err(err);
                }
                out.push(ReferenceGreeks {
                    price,
                    delta,
                    gamma,
                    dv0,
                });
            }
        }
        return Ok(out);
    }
    let params = HestonParams {
        v0: Dual2::<2>::variable(m.v0, 1),
        kappa: Dual2::from_value(m.kappa),
        theta: Dual2::from_value(m.theta),
        sigma_v: Dual2::from_value(m.vol_of_vol),
        rho: Dual2::from_value(m.rho_sv),
    };
    let spot = Dual2::<2>::variable(m.spot, 0);
    let r = Dual2::from_value(-dr.ln() / t);
    let q = Dual2::from_value(-dq.ln() / t);
    let t_ad = Dual2::from_value(t);
    let strikes_ad: Vec<_> = strikes.iter().map(|&k| Dual2::from_value(k)).collect();
    let v_scale = m.v0.max(m.theta).max(1e-4);
    let mut prev: Option<Vec<ReferenceGreeks>> = None;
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
        let jets = CosHestonEngine {
            n_terms: n,
            l_trunc: l,
        }
        .price_strikes(&params, spot, r, q, t_ad, &strikes_ad, option.is_call);
        let values: Vec<_> = jets
            .into_iter()
            .map(|j| ReferenceGreeks {
                price: j.val,
                delta: j.d1[0],
                gamma: j.d2[0][0],
                dv0: j.d1[1],
            })
            .collect();
        if let Some(p) = prev.as_ref()
            && values.iter().zip(p).zip(strikes).all(|((v, old), &k)| {
                let k = kpv(k);
                let max = if option.is_call { s } else { k };
                let intrinsic = if option.is_call { s - k } else { k - s };
                let g_scale = old.gamma.abs().max(max / (m.spot * m.spot));
                let v0_scale = old.dv0.abs().max(max / v_scale);
                // Prevent false convergence when tiny (v0, theta) makes the COS
                // truncation window miss the strike (either a >= 0 or b <= 0).
                let window_covers_strike =
                    l * var_mean.max(1e-12).sqrt() > super::log_ratio(s, k).abs() + 1e-6;
                window_covers_strike
                    && v.price.is_finite()
                    && v.price >= 0.
                    && v.price <= max
                    && v.price >= intrinsic - 64. * f64::EPSILON * max
                    && (v.price - old.price).abs() <= 1e-10 * max
                    && v.delta.is_finite()
                    && (v.delta - old.delta).abs() <= 1e-8 * dq.max(1.)
                    && v.gamma.is_finite()
                    && (v.gamma - old.gamma).abs() <= 1e-8 * g_scale
                    && v.dv0.is_finite()
                    && (v.dv0 - old.dv0).abs() <= 1e-8 * v0_scale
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
    raw: Vec<(HhwFdValue, f64, Option<f64>)>,
) -> Result<Vec<HhwControlledValue>, PdeError> {
    let ex_spot = m.spot - option.cash_at(0.);
    if option.expiry == 0. || ex_spot <= 0. {
        return Ok(raw
            .into_iter()
            .map(|(v, _, _)| HhwControlledValue {
                raw: v,
                correction: 0.,
                price: v.price,
                greeks: HhwControlledGreeks {
                    raw_dv0: 0.,
                    delta_correction: 0.,
                    gamma_correction: 0.,
                    dv0_correction: 0.,
                    delta: v.delta,
                    gamma: v.gamma,
                    dv0: 0.,
                    vega: 0.,
                },
            })
            .collect());
    }
    let control = HhwDynamics {
        spot: ex_spot,
        rate_vol: 0.,
        ..*m
    };
    let analytic = reference(
        &control,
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
    let fd_owned;
    let fd: &[(HhwFdValue, f64, Option<f64>)] = if m.rate_vol == 0.
        && matches!(option.exercise, HhwExercise::European)
        && option
            .dividends
            .iter()
            .all(|d| d.time == 0. || d.amount == 0.)
    {
        &raw
    } else {
        fd_owned = solve_with_dv0(
            &control,
            cfg,
            &euro,
            strikes,
            risk_free,
            dividend,
            HhwAmericanMethod::default(),
        )?;
        &fd_owned
    };
    let two_sqrt_v0 = 2. * m.v0.sqrt();
    raw.iter()
        .zip(fd)
        .zip(analytic)
        .zip(strikes)
        .map(
            |(((&(raw, raw_dv0, raw_vega), &(fd, fd_dv0, _)), value), &k)| {
                let adjust = |base: f64, exact: f64, grid: f64| {
                    if fd.grid_nodes == 0
                        || !exact.is_finite()
                        || !grid.is_finite()
                        || !base.is_finite()
                    {
                        return (0., base);
                    }
                    let correction = exact - grid;
                    // Preserve the reference when the two grid values cancel exactly.
                    (
                        correction,
                        if base == grid {
                            exact
                        } else {
                            base + correction
                        },
                    )
                };
                let (correction, price) = adjust(raw.price, value.price, fd.price);
                let (delta_correction, delta) = adjust(raw.delta, value.delta, fd.delta);
                let (gamma_correction, gamma) = adjust(raw.gamma, value.gamma, fd.gamma);
                let (dv0_correction, dv0) = adjust(raw_dv0, value.dv0, fd_dv0);
                // The control estimates continuation error. It cannot change the
                // cash amount available on immediate exercise.
                if let Some((intrinsic, delta)) = option.intrinsic_now(m.spot, k, 0.)
                    && price.is_finite()
                    && intrinsic > 0.
                    && (price < intrinsic || raw.price == intrinsic)
                {
                    let gamma = 0.;
                    return Ok(HhwControlledValue {
                        raw,
                        correction: intrinsic - raw.price,
                        price: intrinsic,
                        greeks: HhwControlledGreeks {
                            raw_dv0,
                            delta_correction: delta - raw.delta,
                            gamma_correction: gamma - raw.gamma,
                            dv0_correction: -raw_dv0,
                            delta,
                            gamma,
                            dv0: 0.,
                            vega: 0.,
                        },
                    });
                }
                let vega = if let Some(rv) = raw_vega {
                    rv
                } else if m.v0 == 0. && (m.rate_vol == 0. || m.rho_sr == 0.) {
                    0.
                } else if dv0.is_finite() {
                    two_sqrt_v0 * dv0
                } else {
                    f64::NAN
                };
                if !price.is_finite()
                    || price < 0.
                    || !delta.is_finite()
                    || (raw_dv0.is_finite() && !dv0.is_finite())
                    || (raw_vega.is_some() && !vega.is_finite())
                    || (dv0.is_finite() && !vega.is_finite())
                    || (raw.gamma.is_finite() && !gamma.is_finite())
                {
                    return Err(PdeError::SolverFailed("invalid control-corrected price"));
                }
                Ok(HhwControlledValue {
                    raw,
                    correction,
                    price,
                    greeks: HhwControlledGreeks {
                        raw_dv0,
                        delta_correction,
                        gamma_correction,
                        dv0_correction,
                        delta,
                        gamma,
                        dv0,
                        vega,
                    },
                })
            },
        )
        .collect()
}

/// Control-variate corrected price and Greeks (`delta`, `gamma`, `dv0`, `vega`).
/// The European control has the target's strike, expiry, and option type,
/// at the valuation-time ex-dividend spot, with deterministic rates,
/// no future cash dividends and no early exercise. The raw variance Greek
/// differentiates the rollback at fixed mesh coordinates.
pub fn price_hhw_controlled_option(
    m: &HhwDynamics,
    cfg: &HhwFdConfig,
    option: &HhwOption<'_>,
    risk_free: &impl YieldTermStructure<f64>,
    dividend: &impl YieldTermStructure<f64>,
) -> Result<HhwControlledValue, PdeError> {
    let v = solve_with_dv0(
        m,
        cfg,
        option,
        &[option.strike],
        risk_free,
        dividend,
        HhwAmericanMethod::default(),
    )?;
    Ok(correct(m, cfg, option, &[option.strike], risk_free, dividend, v)?.remove(0))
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
    if option.dividends.iter().any(|d| d.amount > 0.) {
        return Err(PdeError::InvalidParameters(
            "fixed cash breaks strike homogeneity",
        ));
    }
    let v = solve_with_dv0(
        m,
        cfg,
        option,
        strikes,
        risk_free,
        dividend,
        HhwAmericanMethod::default(),
    )?;
    correct(m, cfg, option, strikes, risk_free, dividend, v)
}
