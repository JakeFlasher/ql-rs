use crate::black::VolError;
use crate::{
    EssviSlice, GlobalEssviMotError, GlobalEssviSpec, calibrate_global_essvi, evaluate_essvi_slice,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real};
use ql_math::{MathError, levenberg_marquardt};

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BourgeyGatheralBergomiGuyonSmileSpec<T: Real = f64> {
    pub forward_price: T,
    pub strike_price: T,
    pub maturity: T,
    pub initial_instantaneous_vol: T,
    pub vol_of_vol_eta: T,
    pub spot_vol_corr_rho: T,
    pub hurst_exponent: T,
    pub mean_reversion_lambda: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BourgeyGatheralBergomiGuyonSmileReport<T: Real = f64> {
    pub total_variance_w: T,
    pub spot_variance_functional_c_x_xi: T,
    pub variance_autocorr_functional_c_xi_xi: T,
    pub cross_derivative_functional_c_mu: T,
    pub atm_implied_vol_second_order: T,
    pub atm_skew_st: T,
    pub atm_curvature_kt: T,
    pub strike_implied_vol: T,
    pub first_order_ssr: T,
    pub second_order_ssr: T,
}

#[doc(hidden)]
pub fn gamma_real<T: Real>(z: T) -> T {
    // Lanczos approximation with Euler reflection, evaluated entirely in the scalar/AD domain.
    const COEFF: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z.val() < 0.5 {
        if z.val() < 0.0 && z.val() == z.val().trunc() {
            return T::from_f64(f64::NAN);
        }
        let pi = T::from_f64(std::f64::consts::PI);
        pi / ((pi * z).sin() * gamma_real(T::one() - z))
    } else {
        let zz = z - 1.0;
        let mut x = T::from_f64(COEFF[0]);
        for (i, &c) in COEFF.iter().enumerate().skip(1) {
            x += T::from_f64(c) / (zz + i as f64);
        }
        let q = zz + 7.5;
        T::from_f64((2.0 * std::f64::consts::PI).sqrt()) * q.pow(zz + 0.5) * (-q).exp() * x
    }
}

pub fn evaluate_bourgey_gatheral_bergomi_guyon_expansion<T: Real>(
    s: &BourgeyGatheralBergomiGuyonSmileSpec<T>,
) -> BourgeyGatheralBergomiGuyonSmileReport<T> {
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let h = s
        .hurst_exponent
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.49));
    let lam = s.mean_reversion_lambda.max_val(T::from_f64(1e-8));
    let lt = lam * t;
    let damp1 = if lt.abs().val() < 1e-4 {
        T::one() - lt / T::from_f64(2.0) + lt * lt / T::from_f64(6.0)
    } else {
        (T::one() - (-lt).exp()) / lt
    };
    let damp2 = if (T::from_f64(2.0) * lt).abs().val() < 1e-4 {
        T::one() - lt + T::from_f64(2.0) * lt * lt / T::from_f64(3.0)
    } else {
        (T::one() - (-T::from_f64(2.0) * lt).exp()) / (T::from_f64(2.0) * lt)
    };
    let sigma0 = s.initial_instantaneous_vol.max_val(T::from_f64(1e-6));
    let xi0 = sigma0 * sigma0;
    let gh = gamma_real(h + T::from_f64(0.5));
    let cxxi = (s.spot_vol_corr_rho * s.vol_of_vol_eta * xi0.pow(T::from_f64(1.5))
        / (gh * (h + T::from_f64(0.5)) * (h + T::from_f64(1.5))))
        * t.pow(h + T::from_f64(1.5))
        * damp1;
    let cxi = (s.vol_of_vol_eta * s.vol_of_vol_eta * xi0 * xi0
        / (gh * gh * (T::from_f64(2.0) * h + T::one()) * (h + T::one())))
        * t.pow(T::from_f64(2.0) * h + T::from_f64(2.0))
        * damp2;
    let cmu = (s.spot_vol_corr_rho
        * s.spot_vol_corr_rho
        * s.vol_of_vol_eta
        * s.vol_of_vol_eta
        * xi0
        * xi0
        / (gh
            * gh
            * (h + T::from_f64(0.5))
            * (T::from_f64(2.0) * h + T::one())
            * (h + T::from_f64(2.0))))
        * t.pow(T::from_f64(2.0) * h + T::from_f64(2.0))
        * damp1
        * damp1;
    let w = xi0 * t + cxi + T::from_f64(2.0) * cxxi + cmu;
    let atm_vol = (w / t).max_val(T::zero()).sqrt();
    let skew = cxxi / (T::from_f64(2.0) * xi0 * t * t);
    let curvature = (cxi + cmu) / (xi0 * t * t).max_val(T::from_f64(1e-12));
    let k = (s.strike_price / s.forward_price.max_val(T::from_f64(1e-12))).ln();
    let strike_vol =
        (atm_vol + skew * k + T::from_f64(0.5) * curvature * k * k).max_val(T::from_f64(1e-6));
    let ssr1 = (h + T::from_f64(1.5)) / (h + T::from_f64(0.5));
    let ssr2 = ssr1 * (T::one() + s.vol_of_vol_eta * s.vol_of_vol_eta * t / T::from_f64(6.0));
    BourgeyGatheralBergomiGuyonSmileReport {
        total_variance_w: w,
        spot_variance_functional_c_x_xi: cxxi,
        variance_autocorr_functional_c_xi_xi: cxi,
        cross_derivative_functional_c_mu: cmu,
        atm_implied_vol_second_order: atm_vol,
        atm_skew_st: skew,
        atm_curvature_kt: curvature,
        strike_implied_vol: strike_vol,
        first_order_ssr: ssr1,
        second_order_ssr: ssr2,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MingoneGlobalArbitrageFreeEssviSpec<T: Real = f64> {
    pub expiries: Vec<T>,
    pub raw_theta_increments: Vec<T>,
    pub raw_rho_params: Vec<T>,
    pub raw_psi_fractions: Vec<T>,
    pub test_log_moneyness_grid: Vec<T>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct MingoneGlobalArbitrageFreeEssviReport<T: Real = f64> {
    pub calibrated_thetas: Vec<T>,
    pub calibrated_rhos: Vec<T>,
    pub calibrated_psis: Vec<T>,
    pub slice0_implied_vols: Vec<T>,
    pub slice1_implied_vols: Vec<T>,
    pub min_durrleman_butterfly_g: T,
    pub min_calendar_variance_spread: T,
    pub atm_skew_slice0: T,
    pub atm_total_var_error: T,
}

/// Compatibility entry point. Invalid inputs return empty vectors and NaN diagnostics.
pub fn evaluate_mingone_global_arbitrage_free_essvi<T: Real>(
    s: &MingoneGlobalArbitrageFreeEssviSpec<T>,
) -> MingoneGlobalArbitrageFreeEssviReport<T> {
    try_evaluate_mingone_global_arbitrage_free_essvi(s).unwrap_or_else(|_| {
        let missing = T::from_f64(f64::NAN);
        MingoneGlobalArbitrageFreeEssviReport {
            calibrated_thetas: Vec::new(),
            calibrated_rhos: Vec::new(),
            calibrated_psis: Vec::new(),
            slice0_implied_vols: Vec::new(),
            slice1_implied_vols: Vec::new(),
            min_durrleman_butterfly_g: missing,
            min_calendar_variance_spread: missing,
            atm_skew_slice0: missing,
            atm_total_var_error: missing,
        }
    })
}

/// Map latent coordinates to target levels, then enforce the global bounds.
/// The reported Durrleman and calendar minima are evaluated on the supplied grid.
pub fn try_evaluate_mingone_global_arbitrage_free_essvi<T: Real>(
    s: &MingoneGlobalArbitrageFreeEssviSpec<T>,
) -> Result<MingoneGlobalArbitrageFreeEssviReport<T>, GlobalEssviMotError> {
    ql_ad::TapeScope::rollback_on_err(|| evaluate_latent_slices(s))
}

fn evaluate_latent_slices<T: Real>(
    s: &MingoneGlobalArbitrageFreeEssviSpec<T>,
) -> Result<MingoneGlobalArbitrageFreeEssviReport<T>, GlobalEssviMotError> {
    use GlobalEssviMotError::{InvalidInput, NonFinite};
    let n = s.expiries.len();
    let grid = &s.test_log_moneyness_grid;
    if n == 0
        || grid.is_empty()
        || s.raw_theta_increments.len() != n
        || s.raw_psi_fractions.len() != n
        || s.raw_rho_params.len() != n
    {
        return Err(InvalidInput(
            "expected one latent triple per expiry and a nonempty grid",
        ));
    }
    if !s
        .raw_theta_increments
        .iter()
        .chain(&s.raw_rho_params)
        .chain(&s.raw_psi_fractions)
        .chain(grid)
        .all(Real::all_lanes_finite)
    {
        return Err(NonFinite);
    }
    let mut spec = GlobalEssviSpec {
        expiries: s.expiries.clone(),
        theta: Vec::with_capacity(n),
        rho: Vec::with_capacity(n),
        psi: Vec::with_capacity(n),
        smooth_order: 16.,
    };
    let mut theta = T::zero();
    for i in 0..n {
        let u = s.raw_theta_increments[i];
        let inc = if u.val() > 0. {
            u + (-u).exp().ln_1p()
        } else {
            u.exp().ln_1p()
        };
        theta += inc + 1e-4;
        let rho = s.raw_rho_params[i].tanh() * 0.95;
        let d = T::one() + rho.abs();
        let cap = (T::from_f64(3.95) / d).min_val((theta / d * 3.95).sqrt());
        let floor = if i == 0 {
            T::zero()
        } else {
            spec.psi[i - 1] * (T::one() + spec.rho[i - 1].abs()) / (T::one() - rho.abs() * 0.2)
        };
        let v = s.raw_psi_fractions[i];
        let fraction = if v.val() >= 0. {
            T::one() / (T::one() + (-v).exp())
        } else {
            let e = v.exp();
            e / (T::one() + e)
        };
        spec.theta.push(theta);
        spec.rho.push(rho);
        spec.psi.push(
            (floor + fraction * (cap - floor).max_val(T::from_f64(1e-4)))
                .max_val(T::from_f64(f64::MIN_POSITIVE)),
        );
    }
    let slices = calibrate_global_essvi(&spec)?.slices;
    let first = &slices[0];
    let mut vols = [
        Vec::with_capacity(grid.len()),
        Vec::with_capacity(grid.len()),
    ];
    let mut gmin = T::from_f64(f64::MAX);
    let mut cmin = if n > 1 { gmin } else { T::one() };
    for &k in grid {
        let mut previous = T::zero();
        for (i, slice) in slices.iter().enumerate() {
            let w = evaluate_essvi_slice(slice, k);
            if !w.all_lanes_finite() || w.val() <= 0. {
                return Err(NonFinite);
            }
            if i < 2 {
                let v = (w / slice.expiry).sqrt();
                if !v.all_lanes_finite() {
                    return Err(NonFinite);
                }
                vols[i].push(v);
            }
            if i > 0 {
                cmin = cmin.min_val(w - previous);
            }
            previous = w;
            let phi = slice.psi / slice.theta;
            let u = phi * k + slice.rho;
            let d = T::one() - slice.rho * slice.rho;
            let q = (u * u + d).sqrt();
            let wp = slice.psi * 0.5 * (slice.rho + u / q);
            let wpp = slice.psi * phi * d / (q * q * q * 2.);
            let g = (T::one() - k * wp / (w * 2.)).powf(2.)
                - wp * wp * 0.25 * (T::one() / w + 0.25)
                + wpp * 0.5;
            if !g.all_lanes_finite() {
                return Err(NonFinite);
            }
            gmin = gmin.min_val(g);
        }
    }
    if n == 1 {
        vols[1] = vols[0].clone();
    }
    let [slice0_implied_vols, slice1_implied_vols] = vols;
    let skew = first.rho * first.psi * 0.5 / first.theta.sqrt() / first.expiry.sqrt();
    if !skew.all_lanes_finite() || !cmin.all_lanes_finite() {
        return Err(NonFinite);
    }
    Ok(MingoneGlobalArbitrageFreeEssviReport {
        calibrated_thetas: slices.iter().map(|s| s.theta).collect(),
        calibrated_rhos: spec.rho,
        calibrated_psis: slices.iter().map(|s| s.psi).collect(),
        slice0_implied_vols,
        slice1_implied_vols,
        min_durrleman_butterfly_g: gmin,
        min_calendar_variance_spread: cmin,
        atm_skew_slice0: skew,
        atm_total_var_error: (evaluate_essvi_slice(first, T::zero()) - first.theta).abs(),
    })
}

pub use volsurf::smile::{SabrSmile, SviSmile};
pub use volsurf::surface::{EssviSurface, SsviSurface};
pub use volsurf::{
    DupireLocalVol as DupireTotalVarianceFormula, SmileSection, Strike, Tenor, Vol, VolSurface,
};
pub type DupireLocalVol = DupireTotalVarianceFormula;
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BergomiForwardStartNapoleonVolSpec<T: Real = f64> {
    pub initial_forward_variance: T,
    pub vol_of_vol_omega: T,
    pub kappa_short_k1: T,
    pub kappa_long_k2: T,
    pub long_factor_weight_theta: T,
    pub factor_corr_rho12: T,
    pub spot_vol_corr_rho_s1: T,
    pub spot_vol_corr_rho_s2: T,
    pub forward_start_t1: T,
    pub forward_end_t2: T,
    pub forward_moneyness_k: T,
    pub napoleon_base_coupon: T,
    pub napoleon_global_floor: T,
    pub napoleon_subperiods_m: usize,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BergomiForwardStartNapoleonVolReport<T: Real = f64> {
    pub forward_variance_log_vol: T,
    pub forward_atm_implied_vol: T,
    pub forward_start_atm_skew: T,
    pub forward_start_smile_vol_at_k: T,
    pub forward_start_call_price_pct: T,
    pub constant_vol_napoleon_coupon: T,
    pub bergomi_stoch_vol_napoleon_coupon: T,
    pub napoleon_vol_of_vol_convexity_value: T,
}
pub fn evaluate_bergomi_forward_start_smile_and_napoleon_convexity<T: Real>(
    s: &BergomiForwardStartNapoleonVolSpec<T>,
) -> BergomiForwardStartNapoleonVolReport<T> {
    const Z_GH9: [f64; 9] = [
        -4.512745863399783,
        -3.20542900285647,
        -2.07684797867783,
        -1.0232556637891326,
        0.0,
        1.0232556637891326,
        2.07684797867783,
        3.20542900285647,
        4.512745863399783,
    ];
    const W_GH9: [f64; 9] = [
        2.2345844007746583e-05,
        0.002789141321231769,
        0.04991640676521787,
        0.24409750289493945,
        0.40634920634920635,
        0.24409750289493945,
        0.04991640676521787,
        0.002789141321231769,
        2.2345844007746583e-05,
    ];
    let t1 = s.forward_start_t1.max_val(T::from_f64(1e-8));
    let dt = (s.forward_end_t2 - t1).max_val(T::from_f64(1e-8));
    let k1 = s.kappa_short_k1;
    let k2 = s.kappa_long_k2;
    let a = dt * crate::normal_sabr::decay_ratio(k1 * dt);
    let b = dt * crate::normal_sabr::decay_ratio(k2 * dt);
    let theta = s.long_factor_weight_theta;
    let rho = s.factor_corr_rho12;
    let v1 = t1 * crate::normal_sabr::decay_ratio(k1 * t1 * 2.0);
    let v2 = t1 * crate::normal_sabr::decay_ratio(k2 * t1 * 2.0);
    let v12 = t1 * crate::normal_sabr::decay_ratio((k1 + k2) * t1);
    let ker_t1 =
        (a * a * v1 + theta * theta * b * b * v2 + T::from_f64(2.0) * theta * rho * a * b * v12)
            .max_val(T::from_f64(1e-12))
            .sqrt();
    let logvol = (s.vol_of_vol_omega.abs() * ker_t1 / dt).abs();
    let iv = (s.initial_forward_variance.abs()
        + s.vol_of_vol_omega
            * s.vol_of_vol_omega
            * (a * a + theta * theta * b * b + T::from_f64(2.0) * theta * rho * a * b)
            / dt)
        .max_val(T::from_f64(1e-12))
        .sqrt();
    let atm = iv;
    let skew = (s.spot_vol_corr_rho_s1 * a + s.spot_vol_corr_rho_s2 * theta * b)
        * s.vol_of_vol_omega
        / (dt.sqrt() * atm.max_val(T::from_f64(1e-8)));
    let smile = (atm + skew * (s.forward_moneyness_k - T::one())).max_val(T::from_f64(1e-8));
    let d1 = ((T::one() / s.forward_moneyness_k.max_val(T::from_f64(1e-8))).ln()
        + T::from_f64(0.5) * smile * smile * dt)
        / (smile * dt.sqrt());
    let call = (d1.norm_cdf() - s.forward_moneyness_k * (d1 - smile * dt.sqrt()).norm_cdf())
        .max_val(T::zero());
    let m = s.napoleon_subperiods_m.max(1);
    let dtau = dt / T::from_f64(m as f64);
    let c_m = (m as f64 / (m as f64 + 1.0)).sqrt();
    let nap_eval = |sig_sub: T| {
        let raw = s.napoleon_base_coupon
            - T::from_f64(c_m) * sig_sub * dtau.sqrt()
            - T::from_f64(0.5) * sig_sub * sig_sub * dtau;
        let diff = raw - s.napoleon_global_floor;
        s.napoleon_global_floor
            + T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-12)).sqrt())
    };
    let const_coupon = nap_eval(atm);
    let mut stoch = T::zero();
    for j in 0..9 {
        let sig_z = atm
            * (T::from_f64(0.5) * logvol * T::from_f64(Z_GH9[j])
                - T::from_f64(0.125) * logvol * logvol)
                .exp();
        stoch += T::from_f64(W_GH9[j]) * nap_eval(sig_z);
    }
    BergomiForwardStartNapoleonVolReport {
        forward_variance_log_vol: logvol,
        forward_atm_implied_vol: atm,
        forward_start_atm_skew: skew,
        forward_start_smile_vol_at_k: smile,
        forward_start_call_price_pct: call,
        constant_vol_napoleon_coupon: const_coupon,
        bergomi_stoch_vol_napoleon_coupon: stoch,
        napoleon_vol_of_vol_convexity_value: (stoch - const_coupon).max_val(T::zero()),
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GuyonMarkovianProjectionLsvSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub forward_start_t1: T,
    pub atm_vol: T,
    pub market_atm_skew: T,
    pub market_atm_curvature: T,
    pub sv_v0: T,
    pub sv_kappa: T,
    pub sv_eta: T,
    pub sv_rho: T,
    pub sv_mixing_weight_eta: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GuyonMarkovianProjectionLsvReport<T: Real = f64> {
    pub dupire_local_vol_at_strike: T,
    pub conditional_expected_sv_at_strike: T,
    pub calibrated_lsv_leverage_at_strike: T,
    pub lsv_reconstructed_implied_vol: T,
    pub calibration_implied_vol_error: T,
    pub lsv_skew_stickiness_ratio_ssr: T,
    pub lsv_forward_start_atm_skew: T,
}
pub fn evaluate_guyon_markovian_projection_lsv_smile<T: Real>(
    s: &GuyonMarkovianProjectionLsvSpec<T>,
) -> GuyonMarkovianProjectionLsvReport<T> {
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let x = (s.strike / s.forward).ln();
    let eta = s.sv_mixing_weight_eta.max_val(T::zero()).min_val(T::one());
    let k = s.sv_kappa;
    let i1 = t * crate::normal_sabr::decay_ratio(k * t);
    let i2 = t * t * crate::normal_sabr::decay_moment2(k * t);
    let isv2 = t * t * crate::normal_sabr::decay_moment2(k * t * 2.0);
    let m_c1 = s.sv_rho * s.sv_eta / s.atm_vol.max_val(T::from_f64(1e-8)) * i2 / (t * t);
    let m_c2 =
        T::from_f64(0.5) * s.sv_eta * s.sv_eta * (T::one() - s.sv_rho * s.sv_rho) * isv2 / (t * t);
    let d_c0 = s.atm_vol * s.atm_vol;
    let d_c1 = T::from_f64(4.0) * s.atm_vol * s.market_atm_skew;
    let d_c2 = T::from_f64(3.0) * s.atm_vol * s.market_atm_curvature
        + T::from_f64(6.0) * s.market_atm_skew * s.market_atm_skew;
    let m = (T::one() + eta * (m_c1 * x + m_c2 * x * x)).max_val(T::from_f64(1e-6));
    let dup2 = (d_c0 + d_c1 * x + d_c2 * x * x).max_val(T::from_f64(1e-8));
    let dup = dup2.sqrt();
    let cond = s.sv_v0 * m;
    let lev = dup / cond.sqrt();
    let gl = [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.525532409916329,
        -0.1834346424956498,
        0.1834346424956498,
        0.525532409916329,
        0.7966664774136267,
        0.9602898564975363,
    ];
    let gw = [
        0.10122853629037626,
        0.22238103445337448,
        0.31370664587788727,
        0.362683783378362,
        0.362683783378362,
        0.31370664587788727,
        0.22238103445337448,
        0.10122853629037626,
    ];
    let mut integ = T::zero();
    for j in 0..8 {
        let u = T::from_f64(0.5) * (T::one() + T::from_f64(gl[j]));
        let y = u * x;
        let d = (d_c0 + d_c1 * y + d_c2 * y * y)
            .max_val(T::from_f64(1e-8))
            .sqrt();
        let my = (T::one() + eta * (m_c1 * y + m_c2 * y * y)).max_val(T::from_f64(1e-6));
        let cond_y = (s.sv_v0 * my).max_val(T::from_f64(1e-12));
        let sqrt_cond_y = cond_y.sqrt();
        let lev_y = d / sqrt_cond_y;
        let eff_vol_y = (lev_y * sqrt_cond_y).max_val(T::from_f64(1e-12));
        integ += T::from_f64(0.5 * gw[j]) / eff_vol_y;
    }
    let rec = T::one() / integ.max_val(T::from_f64(1e-12));
    let mkt = s.atm_vol + s.market_atm_skew * x + T::from_f64(0.5) * s.market_atm_curvature * x * x;
    let rem = t - s.forward_start_t1;
    let i2r = crate::normal_sabr::decay_moment2(k * rem);
    let i2t = i2 / (t * t);
    let ssr = (T::one() - eta) * T::from_f64(2.0)
        + eta * (T::from_f64(0.5) * t * i1 / i2.max_val(T::from_f64(1e-12)));
    GuyonMarkovianProjectionLsvReport {
        dupire_local_vol_at_strike: dup,
        conditional_expected_sv_at_strike: cond,
        calibrated_lsv_leverage_at_strike: lev,
        lsv_reconstructed_implied_vol: rec,
        calibration_implied_vol_error: (rec - mkt).abs(),
        lsv_skew_stickiness_ratio_ssr: ssr,
        lsv_forward_start_atm_skew: s.market_atm_skew
            * ((T::one() - eta) * (rem / t).max_val(T::zero()).sqrt()
                + eta * i2r / i2t.max_val(T::from_f64(1e-12))),
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdSviSmile<T: Real> {
    pub forward: T,
    pub expiry: T,
    pub a: T,
    pub b: T,
    pub rho: T,
    pub m: T,
    pub sigma: T,
}
impl<T: Real> AdSviSmile<T> {
    pub fn try_new(
        forward: T,
        expiry: T,
        a: T,
        b: T,
        rho: T,
        m: T,
        sigma: T,
    ) -> Result<Self, VolError> {
        if !forward.all_lanes_finite()
            || !expiry.all_lanes_finite()
            || !a.all_lanes_finite()
            || !b.all_lanes_finite()
            || !rho.all_lanes_finite()
            || !m.all_lanes_finite()
            || !sigma.all_lanes_finite()
            || forward.val() <= 0.0
            || expiry.val() <= 0.0
            || b.val() < 0.0
            || sigma.val() <= 0.0
            || rho.val().abs() >= 1.0
        {
            return Err(VolError::InvalidInput);
        }
        Ok(Self {
            forward,
            expiry,
            a,
            b,
            rho,
            m,
            sigma,
        })
    }
    pub fn new(forward: T, expiry: T, a: T, b: T, rho: T, m: T, sigma: T) -> Self {
        Self::try_new(forward, expiry, a, b, rho, m, sigma).expect("valid SVI parameters")
    }
    pub fn from_svi(s: &SviSmile) -> Self {
        Self::new(
            T::from_f64(s.forward()),
            T::from_f64(s.expiry()),
            T::from_f64(s.a()),
            T::from_f64(s.b()),
            T::from_f64(s.rho()),
            T::from_f64(s.m()),
            T::from_f64(s.sigma()),
        )
    }
    pub fn total_variance(&self, strike: T) -> T {
        let k = (strike / self.forward).ln();
        let d = k - self.m;
        self.a + self.b * (self.rho * d + (d * d + self.sigma * self.sigma).sqrt())
    }
    pub fn vol(&self, strike: T) -> T {
        (self.total_variance(strike) / self.expiry).sqrt()
    }
    pub fn eval(&self, strike: T) -> T {
        self.vol(strike)
    }
    pub fn variance(&self, strike: T) -> T {
        self.total_variance(strike)
    }
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdSabrSmile<T: Real> {
    pub forward: T,
    pub expiry: T,
    pub alpha: T,
    pub beta: T,
    pub rho: T,
    pub nu: T,
}
impl<T: Real> AdSabrSmile<T> {
    pub fn try_new(
        forward: T,
        expiry: T,
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
    ) -> Result<Self, VolError> {
        if !forward.all_lanes_finite()
            || !expiry.all_lanes_finite()
            || !alpha.all_lanes_finite()
            || !beta.all_lanes_finite()
            || !rho.all_lanes_finite()
            || !nu.all_lanes_finite()
            || forward.val() <= 0.0
            || expiry.val() <= 0.0
            || alpha.val() <= 0.0
            || !(0.0..=1.0).contains(&beta.val())
            || nu.val() < 0.0
            || rho.val().abs() >= 1.0
        {
            return Err(VolError::InvalidInput);
        }
        Ok(Self {
            forward,
            expiry,
            alpha,
            beta,
            rho,
            nu,
        })
    }
    pub fn new(forward: T, expiry: T, alpha: T, beta: T, rho: T, nu: T) -> Self {
        Self::try_new(forward, expiry, alpha, beta, rho, nu).expect("valid SABR parameters")
    }
    pub fn from_sabr(s: &SabrSmile) -> Self {
        Self::new(
            T::from_f64(s.forward()),
            T::from_f64(s.expiry()),
            T::from_f64(s.alpha()),
            T::from_f64(s.beta()),
            T::from_f64(s.rho()),
            T::from_f64(s.nu()),
        )
    }
    pub fn vol(&self, strike: T) -> T {
        let f = self.forward;
        let k = strike;
        let omb = T::one() - self.beta;
        let ln = (f / k).ln();
        let mid = (f * k).pow(omb / T::from_f64(2.0));
        let omb_ln2 = omb * omb * ln * ln;
        let denom = mid
            * (T::one() + omb_ln2 / T::from_f64(24.0) + omb_ln2 * omb_ln2 / T::from_f64(1920.0));
        let z = self.nu / self.alpha * mid * ln;
        let ratio = crate::normal_sabr::sabr_z_over_chi(z, self.rho);
        let corr = T::one()
            + self.expiry
                * (omb * omb * self.alpha * self.alpha / (T::from_f64(24.0) * mid * mid)
                    + self.rho * self.beta * self.nu * self.alpha / (T::from_f64(4.0) * mid)
                    + (T::from_f64(2.0) - T::from_f64(3.0) * self.rho * self.rho)
                        * self.nu
                        * self.nu
                        / T::from_f64(24.0));
        self.alpha / denom * ratio * corr
    }
    pub fn eval(&self, strike: T) -> T {
        self.vol(strike)
    }
    pub fn variance(&self, strike: T) -> T {
        let v = self.vol(strike);
        v * v * self.expiry
    }
}
pub fn svi_quote_sensitivities<T: Real>(smile: &AdSviSmile<T>, strike: T) -> [T; 5] {
    let k = (strike / smile.forward).ln();
    let d = k - smile.m;
    let q = (d * d + smile.sigma * smile.sigma).sqrt();
    [
        T::one(),
        smile.rho * d + q,
        smile.b * d,
        -smile.b * (smile.rho + d / q),
        smile.b * smile.sigma / q,
    ]
}
fn sabr_vol_and_sensitivities<T: Real>(smile: &AdSabrSmile<T>, strike: T) -> (T, [T; 4]) {
    // A small forward-mode jet keeps the quote sensitivities in the same AD
    // domain as the supplied smile.  Converting an inner `Dual<4>` to f64
    // would otherwise discard, e.g., mixed derivatives when `T` itself is a
    // Dual or TapeVar.
    #[derive(Copy, Clone)]
    struct Jet<U: Real> {
        v: U,
        d: [U; 4],
    }
    let constant = |v: T| Jet {
        v,
        d: [T::zero(); 4],
    };
    let variable = |v: T, i: usize| {
        let mut d = [T::zero(); 4];
        d[i] = T::one();
        Jet { v, d }
    };
    let add = |a: Jet<T>, b: Jet<T>| Jet {
        v: a.v + b.v,
        d: std::array::from_fn(|i| a.d[i] + b.d[i]),
    };
    let sub = |a: Jet<T>, b: Jet<T>| Jet {
        v: a.v - b.v,
        d: std::array::from_fn(|i| a.d[i] - b.d[i]),
    };
    let mul = |a: Jet<T>, b: Jet<T>| Jet {
        v: a.v * b.v,
        d: std::array::from_fn(|i| a.d[i] * b.v + a.v * b.d[i]),
    };
    let div = |a: Jet<T>, b: Jet<T>| Jet {
        v: a.v / b.v,
        d: std::array::from_fn(|i| (a.d[i] * b.v - a.v * b.d[i]) / (b.v * b.v)),
    };
    let scale = |a: Jet<T>, c: T| Jet {
        v: a.v * c,
        d: std::array::from_fn(|i| a.d[i] * c),
    };
    let ln = |a: Jet<T>| Jet {
        v: a.v.ln(),
        d: std::array::from_fn(|i| a.d[i] / a.v),
    };
    let sqrt = |a: Jet<T>| {
        let v = a.v.sqrt();
        if v.val().abs() < 1e-15 {
            Jet {
                v,
                d: [T::zero(); 4],
            }
        } else {
            Jet {
                v,
                d: std::array::from_fn(|i| a.d[i] / (T::from_f64(2.0) * v)),
            }
        }
    };
    let f = constant(smile.forward);
    let k = constant(strike);
    let expiry = constant(smile.expiry);
    let alpha = variable(smile.alpha, 0);
    let beta = variable(smile.beta, 1);
    let rho = variable(smile.rho, 2);
    let nu = variable(smile.nu, 3);
    let omb = sub(constant(T::one()), beta);
    let ln_fk = ln(div(f, k));
    // The exponent depends on beta, so construct it as a jet rather than
    // using `powf` with a scalar exponent.
    let mid = {
        let log_fk = ln(mul(f, k));
        let exponent = scale(omb, T::from_f64(0.5));
        let v = (log_fk.v * exponent.v).exp();
        Jet {
            v,
            d: std::array::from_fn(|i| v * (log_fk.d[i] * exponent.v + log_fk.v * exponent.d[i])),
        }
    };
    let l2 = mul(ln_fk, ln_fk);
    let l4 = mul(l2, l2);
    let omb2 = mul(omb, omb);
    let omb4 = mul(omb2, omb2);
    let one = constant(T::one());
    let denom_corr = add(
        one,
        add(
            scale(mul(omb2, l2), T::from_f64(1.0 / 24.0)),
            scale(mul(omb4, l4), T::from_f64(1.0 / 1920.0)),
        ),
    );
    let denom = mul(mid, denom_corr);
    let z = div(mul(nu, mul(mid, ln_fk)), alpha);
    let ratio = if z.v.val().abs() <= 0.05 {
        let mut coefficients = [one; 17];
        let (mut prev, mut current) = (one, rho);
        coefficients[1] = scale(rho, T::from_f64(0.5));
        for (n, coefficient) in coefficients.iter_mut().enumerate().skip(2) {
            let next = scale(
                sub(
                    scale(mul(rho, current), T::from_f64((2 * n - 1) as f64)),
                    scale(prev, T::from_f64((n - 1) as f64)),
                ),
                T::from_f64(1.0 / n as f64),
            );
            *coefficient = scale(next, T::from_f64(1.0 / (n + 1) as f64));
            (prev, current) = (current, next);
        }
        let mut p = coefficients[16];
        for &coefficient in coefficients[..16].iter().rev() {
            p = add(mul(p, z), coefficient);
        }
        div(one, p)
    } else {
        let numerator = mul(z, sub(z, scale(rho, T::from_f64(2.0))));
        let d = sqrt(add(one, numerator));
        let dm1 = div(numerator, add(d, one));
        let log1p = |a: Jet<T>| Jet {
            v: a.v.ln_1p(),
            d: std::array::from_fn(|i| a.d[i] / (T::one() + a.v)),
        };
        let chi = if z.v.val() >= rho.v.val() {
            log1p(div(add(dm1, z), sub(one, rho)))
        } else {
            scale(log1p(div(sub(dm1, z), add(one, rho))), -T::one())
        };
        div(z, chi)
    };
    let fk_pow_omb = mul(mid, mid);
    let term1 = div(
        scale(mul(omb2, mul(alpha, alpha)), T::from_f64(1.0 / 24.0)),
        fk_pow_omb,
    );
    let term2 = div(
        scale(mul(mul(rho, beta), mul(nu, alpha)), T::from_f64(0.25)),
        mid,
    );
    let term3 = scale(
        mul(
            sub(
                constant(T::from_f64(2.0)),
                scale(mul(rho, rho), T::from_f64(3.0)),
            ),
            mul(nu, nu),
        ),
        T::from_f64(1.0 / 24.0),
    );
    let corr = add(one, mul(expiry, add(term1, add(term2, term3))));
    let vol = mul(div(alpha, denom), mul(ratio, corr));
    (vol.v, vol.d)
}
pub fn sabr_quote_sensitivities<T: Real>(smile: &AdSabrSmile<T>, strike: T) -> [T; 4] {
    sabr_vol_and_sensitivities(smile, strike).1
}

struct SviDurrlemanTerms<T> {
    g: T,
    k: T,
    d: T,
    sig2: T,
    q: T,
    w: T,
    wp: T,
    u: T,
}

fn svi_durrleman_terms<T: Real>(smile: &AdSviSmile<T>, strike: T) -> SviDurrlemanTerms<T> {
    let k = (strike / smile.forward).ln();
    let d = k - smile.m;
    let sig2 = smile.sigma * smile.sigma;
    let q = (d * d + sig2).sqrt();
    let w = smile.a + smile.b * (smile.rho * d + q);
    let wp = smile.b * (smile.rho + d / q);
    let wpp = smile.b * sig2 / (q * q * q);
    let u = T::one() - k * wp / (w * 2.0);
    let g = u * u - wp * wp * 0.25 * (T::one() / w + 0.25) + wpp * 0.5;
    SviDurrlemanTerms {
        g,
        k,
        d,
        sig2,
        q,
        w,
        wp,
        u,
    }
}

pub fn svi_durrleman_g<T: Real>(smile: &AdSviSmile<T>, strike: T) -> T {
    svi_durrleman_terms(smile, strike).g
}

pub fn svi_risk_neutral_density<T: Real>(smile: &AdSviSmile<T>, strike: T) -> T {
    let k = (strike / smile.forward).ln();
    let w = smile.total_variance(strike).max_val(T::from_f64(1e-14));
    let sqrt_w = w.sqrt();
    let dm = -k / sqrt_w - sqrt_w * 0.5;
    svi_durrleman_g(smile, strike) / (strike * (T::from_f64(2.0 * std::f64::consts::PI) * w).sqrt())
        * (-dm * dm * 0.5).exp()
}

impl<T: Real> AdSviSmile<T> {
    pub fn is_butterfly_arbitrage_free(&self, k_grid: &[f64]) -> bool {
        self.a.val() + self.b.val() * self.sigma.val() * (1.0 - self.rho.val().powi(2)).sqrt()
            >= -1e-12
            && self.b.val() * (1.0 + self.rho.val().abs()) <= 2.0 + 1e-12
            && k_grid
                .iter()
                .all(|&k| svi_durrleman_g(self, self.forward * T::from_f64(k.exp())).val() >= -1e-9)
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SmileStrikeQuote {
    pub strike: f64,
    pub market_vol: f64,
    pub weight: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSabrSmile {
    pub smile: AdSabrSmile<f64>,
    pub quotes: Vec<SmileStrikeQuote>,
    pub rmse: f64,
    pub sensitivity: IftSystemSensitivity,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedSviSmile {
    pub smile: AdSviSmile<f64>,
    pub quotes: Vec<SmileStrikeQuote>,
    pub rmse: f64,
    pub min_durrleman_g: f64,
    pub sensitivity: IftSystemSensitivity,
}

fn valid_smile_quotes(quotes: &[SmileStrikeQuote], min_len: usize) -> bool {
    quotes.len() >= min_len
        && quotes.iter().all(|q| {
            q.strike.is_finite()
                && q.strike > 0.0
                && q.market_vol.is_finite()
                && q.market_vol > 0.0
                && q.weight.is_finite()
                && q.weight >= 0.0
        })
}

fn fill_weighted_quote_residuals<const N: usize>(
    r: &mut DVector<f64>,
    j: &mut DMatrix<f64>,
    quotes: &[SmileStrikeQuote],
    mut eval_vol: impl FnMut(Dual<N>) -> Dual<N>,
) {
    for (i, q) in quotes.iter().enumerate() {
        let d = q.weight.max(0.0).sqrt();
        let y = eval_vol(Dual::from_value(q.strike));
        r[i] = d * (y.val - q.market_vol);
        for a in 0..N {
            j[(i, a)] = d * y.d[a];
        }
    }
}

fn accumulate_weighted_quote_ift<const N: usize>(
    h: &mut DMatrix<f64>,
    jq: &mut DMatrix<f64>,
    param_offset: usize,
    quote_offset: usize,
    quotes: &[SmileStrikeQuote],
    mut eval_vol: impl FnMut(Dual2<N>) -> Dual2<N>,
) -> f64 {
    let mut rss = 0.0;
    for (i, q) in quotes.iter().enumerate() {
        let d = q.weight.max(0.0).sqrt();
        let y = eval_vol(Dual2::from_value(q.strike));
        let rv = d * (y.val - q.market_vol);
        rss += rv * rv;
        for a in 0..N {
            jq[(param_offset + a, quote_offset + i)] = -d * d * y.d1[a];
            for b in 0..N {
                h[(param_offset + a, param_offset + b)] +=
                    d * d * y.d1[a] * y.d1[b] + d * rv * y.d2[a][b];
            }
        }
    }
    rss
}

fn accumulate_penalty_hessian<const N: usize>(h: &mut DMatrix<f64>, p: Dual2<N>) {
    for a in 0..N {
        for b in 0..N {
            h[(a, b)] += p.d1[a] * p.d1[b] + p.val * p.d2[a][b];
        }
    }
}

fn perturb_calibrated_params<const N: usize, T: Real>(
    sensitivity: &IftSystemSensitivity,
    base: [f64; N],
    calibrated_quotes: &[SmileStrikeQuote],
    quotes: &[T],
) -> [T; N] {
    assert_eq!(
        quotes.len(),
        calibrated_quotes.len(),
        "quote vector length ({}) must match calibrated quotes ({})",
        quotes.len(),
        calibrated_quotes.len()
    );
    let j = sensitivity.jacobian_dtheta_dq();
    let mut p = base.map(T::from_f64);
    for a in 0..N {
        for q in 0..calibrated_quotes.len() {
            p[a] += T::from_f64(j[(a, q)]) * (quotes[q] - calibrated_quotes[q].market_vol);
        }
    }
    p
}

fn solve_ift_hessian<const N: usize, T: Real>(
    sensitivity: &IftSystemSensitivity,
    grad: &[T; N],
) -> [T; N] {
    let eye = DMatrix::<f64>::identity(N, N);
    let h_inv = sensitivity.lu.solve(&eye).unwrap_or_else(|| {
        sensitivity
            .j_theta
            .clone()
            .svd(true, true)
            .solve(&eye, 1e-12)
            .expect("SVD IFT Hessian solve failed")
    });
    std::array::from_fn(|a| {
        let mut acc = T::zero();
        for (b, &gb) in grad.iter().enumerate() {
            acc += T::from_f64(h_inv[(a, b)]) * gb;
        }
        acc
    })
}

fn sabr_stationarity_grad<T: Real>(
    forward: f64,
    expiry: f64,
    beta: f64,
    params: [T; 3],
    calibrated_quotes: &[SmileStrikeQuote],
    quotes: &[T],
) -> [T; 3] {
    let smile = AdSabrSmile::new(
        T::from_f64(forward),
        T::from_f64(expiry),
        params[0],
        T::from_f64(beta),
        params[1],
        params[2],
    );
    let mut grad = [T::zero(); 3];
    for (q_spec, &q_val) in calibrated_quotes.iter().zip(quotes.iter()) {
        let w = q_spec.weight.max(0.0);
        if w == 0.0 {
            continue;
        }
        let (v, dv) = sabr_vol_and_sensitivities(&smile, T::from_f64(q_spec.strike));
        let resid = (v - q_val) * w;
        grad[0] += resid * dv[0];
        grad[1] += resid * dv[2];
        grad[2] += resid * dv[3];
    }
    grad
}

fn svi_durrleman_g_and_grad<T: Real>(smile: &AdSviSmile<T>, strike: T) -> (T, [T; 5]) {
    let t = svi_durrleman_terms(smile, strike);
    let dw = svi_quote_sensitivities(smile, strike);
    let q2 = t.q * t.q;
    let q3 = q2 * t.q;
    let q5 = q3 * q2;
    let dwp = [
        T::zero(),
        smile.rho + t.d / t.q,
        smile.b,
        -smile.b * t.sig2 / q3,
        -smile.b * t.d * smile.sigma / q3,
    ];
    let dwpp = [
        T::zero(),
        t.sig2 / q3,
        T::zero(),
        smile.b * t.d * t.sig2 * 3.0 / q5,
        smile.b * smile.sigma * (q2 * 2.0 - t.sig2 * 3.0) / q5,
    ];
    let dg_dw = (t.u * t.k * t.wp + t.wp * t.wp * 0.25) / (t.w * t.w);
    let dg_dwp = -t.u * t.k / t.w - t.wp * 0.5 * (T::one() / t.w + 0.25);
    let dg = std::array::from_fn(|j| dg_dw * dw[j] + dg_dwp * dwp[j] + dwpp[j] * 0.5);
    (t.g, dg)
}

fn svi_stationarity_grad<T: Real>(
    forward: f64,
    expiry: f64,
    params: [T; 5],
    calibrated_quotes: &[SmileStrikeQuote],
    quotes: &[T],
) -> [T; 5] {
    let smile = AdSviSmile::new(
        T::from_f64(forward),
        T::from_f64(expiry),
        params[0],
        params[1],
        params[2],
        params[3],
        params[4],
    );
    let mut grad = [T::zero(); 5];
    for (q_spec, &q_val) in calibrated_quotes.iter().zip(quotes.iter()) {
        let w = q_spec.weight.max(0.0);
        if w == 0.0 {
            continue;
        }
        let k_strike = T::from_f64(q_spec.strike);
        let vol = smile.vol(k_strike);
        let dw = svi_quote_sensitivities(&smile, k_strike);
        let scale = (vol - q_val) * w / (vol * (2.0 * expiry));
        for a in 0..5 {
            grad[a] += scale * dw[a];
        }
    }
    for i in 0..21 {
        let grid_strike = forward * (-1.0 + 2.0 * i as f64 / 20.0).exp();
        let (g, dg) = svi_durrleman_g_and_grad(&smile, T::from_f64(grid_strike));
        if g.val() < 0.0 {
            for a in 0..5 {
                grad[a] += g * dg[a] * 100.0;
            }
        }
    }
    let s = (T::one() - smile.rho * smile.rho).sqrt();
    let floor = smile.a + smile.b * smile.sigma * s;
    if floor.val() < 0.0 {
        let df = [
            T::one(),
            smile.sigma * s,
            -smile.b * smile.sigma * smile.rho / s,
            T::zero(),
            smile.b * s,
        ];
        for a in 0..5 {
            grad[a] += floor * df[a] * 100.0;
        }
    }
    let wing = smile.b * (T::one() + smile.rho.abs()) - 2.0;
    if wing.val() > 0.0 {
        let rho_sgn = if smile.rho.val() >= 0.0 {
            T::one()
        } else {
            -T::one()
        };
        let dw = [
            T::zero(),
            T::one() + smile.rho.abs(),
            smile.b * rho_sgn,
            T::zero(),
            T::zero(),
        ];
        for a in 0..5 {
            grad[a] += wing * dw[a] * 100.0;
        }
    }
    grad
}

impl CalibratedSabrSmile {
    pub fn calibrate(
        forward: f64,
        expiry: f64,
        beta: f64,
        initial: (f64, f64, f64),
        quotes: &[SmileStrikeQuote],
    ) -> Result<Self, MathError> {
        if !forward.is_finite()
            || forward <= 0.0
            || !expiry.is_finite()
            || expiry <= 0.0
            || !(0.0..=1.0).contains(&beta)
            || !initial.0.is_finite()
            || !initial.1.is_finite()
            || !initial.2.is_finite()
            || !valid_smile_quotes(quotes, 3)
        {
            return Err(MathError::NotBracketed);
        }
        let x0 = DVector::from_vec(vec![initial.0, initial.1, initial.2]);
        let residual = |x: &DVector<f64>| {
            let mut r = DVector::zeros(quotes.len());
            let mut j = DMatrix::zeros(quotes.len(), 3);
            let alpha = if x[0].is_finite() {
                x[0].max(1e-8)
            } else {
                1e-8
            };
            let rho = if x[1].is_finite() {
                x[1].clamp(-0.999, 0.999)
            } else {
                0.0
            };
            let nu = if x[2].is_finite() {
                x[2].max(1e-8)
            } else {
                1e-8
            };
            let ad = AdSabrSmile::new(
                Dual::<3>::from_value(forward),
                Dual::<3>::from_value(expiry),
                Dual::<3>::variable(alpha, 0),
                Dual::<3>::from_value(beta),
                Dual::<3>::variable(rho, 1),
                Dual::<3>::variable(nu, 2),
            );
            fill_weighted_quote_residuals(&mut r, &mut j, quotes, |k| ad.vol(k));
            (r, j)
        };
        let mut sol = levenberg_marquardt(x0, residual, 1e-13, 200)?;
        for _ in 0..4 {
            let (r, j) = residual(&sol);
            let cost = r.norm_squared();
            if cost <= 1e-30 {
                break;
            }
            let Some(step) = j.svd(true, true).solve(&(-&r), 1e-14).ok() else {
                break;
            };
            let cand = &sol + &step;
            if !cand.iter().all(|v| v.is_finite()) {
                break;
            }
            let (rc, _) = residual(&cand);
            if rc.norm_squared() < cost {
                sol = cand;
            } else {
                break;
            }
        }
        let smile = AdSabrSmile::try_new(
            forward,
            expiry,
            sol[0].max(1e-8),
            beta,
            sol[1].clamp(-0.999, 0.999),
            sol[2].max(1e-8),
        )
        .map_err(|_| MathError::Singular)?;
        let mut h = DMatrix::zeros(3, 3);
        let mut jq = DMatrix::zeros(3, quotes.len());
        let p = AdSabrSmile::new(
            Dual2::from_value(forward),
            Dual2::from_value(expiry),
            Dual2::<3>::variable(smile.alpha, 0),
            Dual2::from_value(beta),
            Dual2::<3>::variable(smile.rho, 1),
            Dual2::<3>::variable(smile.nu, 2),
        );
        let rss = accumulate_weighted_quote_ift(&mut h, &mut jq, 0, 0, quotes, |k| p.vol(k));
        let rmse = (rss / quotes.len().max(1) as f64).sqrt();
        Ok(Self {
            smile,
            quotes: quotes.to_vec(),
            rmse,
            sensitivity: IftSystemSensitivity::new(h, jq),
        })
    }
    pub fn vol_and_quote_vega(&self, strike: f64) -> (f64, Vec<f64>) {
        let d = sabr_quote_sensitivities(&self.smile, strike);
        let g = [d[0], d[2], d[3]];
        (self.smile.vol(strike), self.sensitivity.vjp(&g))
    }
    pub fn implied_vol_ad<T: Real>(&self, strike: T, quotes: &[T]) -> T {
        let base = [self.smile.alpha, self.smile.rho, self.smile.nu];
        let mut p = perturb_calibrated_params(&self.sensitivity, base, &self.quotes, quotes);
        if T::needs_second_order() {
            let g_p1 = sabr_stationarity_grad(
                self.smile.forward,
                self.smile.expiry,
                self.smile.beta,
                p,
                &self.quotes,
                quotes,
            );
            let q0: Vec<f64> = self.quotes.iter().map(|q| q.market_vol).collect();
            let g0 = sabr_stationarity_grad(
                self.smile.forward,
                self.smile.expiry,
                self.smile.beta,
                base,
                &self.quotes,
                &q0,
            );
            let g_corr: [T; 3] = std::array::from_fn(|a| g_p1[a] - g0[a]);
            let delta = solve_ift_hessian(&self.sensitivity, &g_corr);
            p = std::array::from_fn(|a| p[a] - delta[a]);
        }
        AdSabrSmile::new(
            T::from_f64(self.smile.forward),
            T::from_f64(self.smile.expiry),
            p[0],
            T::from_f64(self.smile.beta),
            p[1],
            p[2],
        )
        .vol(strike)
    }
    pub fn value_and_quote_vega<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&AdSabrSmile<Dual<3>>) -> Dual<3>,
    {
        let p = AdSabrSmile::new(
            Dual::from_value(self.smile.forward),
            Dual::from_value(self.smile.expiry),
            Dual::variable(self.smile.alpha, 0),
            Dual::from_value(self.smile.beta),
            Dual::variable(self.smile.rho, 1),
            Dual::variable(self.smile.nu, 2),
        );
        let out = pricer(&p);
        (out.val, self.sensitivity.vjp(&out.d))
    }
}

impl CalibratedSviSmile {
    pub fn calibrate(
        forward: f64,
        expiry: f64,
        initial: (f64, f64, f64, f64, f64),
        quotes: &[SmileStrikeQuote],
    ) -> Result<Self, MathError> {
        if !forward.is_finite()
            || forward <= 0.0
            || !expiry.is_finite()
            || expiry <= 0.0
            || !initial.0.is_finite()
            || !initial.1.is_finite()
            || !initial.2.is_finite()
            || !initial.3.is_finite()
            || !initial.4.is_finite()
            || !valid_smile_quotes(quotes, 1)
        {
            return Err(MathError::NotBracketed);
        }
        let grid_strikes: [f64; 21] =
            std::array::from_fn(|i| forward * (-1.0 + 2.0 * i as f64 / 20.0).exp());
        let x0 = DVector::from_vec(vec![initial.0, initial.1, initial.2, initial.3, initial.4]);
        let residual = |x: &DVector<f64>| {
            let rows = quotes.len() + 23;
            let mut r = DVector::zeros(rows);
            let mut j = DMatrix::zeros(rows, 5);
            let a = if x[0].is_finite() { x[0] } else { 0.0 };
            let b = if x[1].is_finite() {
                x[1].max(1e-8)
            } else {
                1e-8
            };
            let rho = if x[2].is_finite() {
                x[2].clamp(-0.999, 0.999)
            } else {
                0.0
            };
            let m = if x[3].is_finite() { x[3] } else { 0.0 };
            let sigma = if x[4].is_finite() {
                x[4].abs().max(1e-8)
            } else {
                1e-8
            };
            let ad = AdSviSmile::new(
                Dual::<5>::from_value(forward),
                Dual::<5>::from_value(expiry),
                Dual::<5>::variable(a, 0),
                Dual::<5>::variable(b, 1),
                Dual::<5>::variable(rho, 2),
                Dual::<5>::variable(m, 3),
                Dual::<5>::variable(sigma, 4),
            );
            fill_weighted_quote_residuals(&mut r, &mut j, quotes, |k| ad.vol(k));
            for (ngrid, &grid_strike) in grid_strikes.iter().enumerate() {
                let strike = Dual::<5>::from_value(grid_strike);
                let g = svi_durrleman_g(&ad, strike).min_val(Dual::<5>::zero());
                let i = quotes.len() + ngrid;
                r[i] = 10.0 * g.val;
                for a in 0..5 {
                    j[(i, a)] = 10.0 * g.d[a];
                }
            }
            let floor = ad.a + ad.b * ad.sigma * (Dual::<5>::one() - ad.rho * ad.rho).sqrt();
            let wing = ad.b * (Dual::<5>::one() + ad.rho.abs()) - 2.0;
            for (offset, p) in [
                (-floor).max_val(Dual::<5>::zero()),
                wing.max_val(Dual::<5>::zero()),
            ]
            .into_iter()
            .enumerate()
            {
                let i = quotes.len() + 21 + offset;
                r[i] = 10.0 * p.val;
                for a in 0..5 {
                    j[(i, a)] = 10.0 * p.d[a];
                }
            }
            (r, j)
        };
        let mut sol = levenberg_marquardt(x0, residual, 1e-13, 200)?;
        for _ in 0..4 {
            let (r, j) = residual(&sol);
            let cost = r.norm_squared();
            if cost <= 1e-30 {
                break;
            }
            let Some(step) = j.svd(true, true).solve(&(-&r), 1e-14).ok() else {
                break;
            };
            let cand = &sol + &step;
            if !cand.iter().all(|v| v.is_finite()) {
                break;
            }
            let (rc, _) = residual(&cand);
            if rc.norm_squared() < cost {
                sol = cand;
            } else {
                break;
            }
        }
        let smile = AdSviSmile::try_new(
            forward,
            expiry,
            sol[0],
            sol[1].max(1e-8),
            sol[2].clamp(-0.999, 0.999),
            sol[3],
            sol[4].abs().max(1e-8),
        )
        .map_err(|_| MathError::Singular)?;
        let rmse = (quotes
            .iter()
            .map(|q| (smile.vol(q.strike) - q.market_vol).powi(2) * q.weight.max(0.0))
            .sum::<f64>()
            / quotes.len().max(1) as f64)
            .sqrt();
        let min_g = grid_strikes
            .iter()
            .map(|&strike| svi_durrleman_g(&smile, strike).val())
            .fold(f64::INFINITY, f64::min);
        let mut h = DMatrix::zeros(5, 5);
        let mut jq = DMatrix::zeros(5, quotes.len());
        let p2 = AdSviSmile::new(
            Dual2::<5>::from_value(forward),
            Dual2::<5>::from_value(expiry),
            Dual2::<5>::variable(smile.a, 0),
            Dual2::<5>::variable(smile.b, 1),
            Dual2::<5>::variable(smile.rho, 2),
            Dual2::<5>::variable(smile.m, 3),
            Dual2::<5>::variable(smile.sigma, 4),
        );
        accumulate_weighted_quote_ift(&mut h, &mut jq, 0, 0, quotes, |k| p2.vol(k));
        for &grid_strike in &grid_strikes {
            let strike = Dual2::<5>::from_value(grid_strike);
            let p = svi_durrleman_g(&p2, strike).min_val(Dual2::<5>::zero()) * 10.0;
            accumulate_penalty_hessian(&mut h, p);
        }
        let floor = p2.a + p2.b * p2.sigma * (Dual2::<5>::one() - p2.rho * p2.rho).sqrt();
        let wing = p2.b * (Dual2::<5>::one() + p2.rho.abs()) - 2.0;
        for p in [
            (-floor).max_val(Dual2::<5>::zero()),
            wing.max_val(Dual2::<5>::zero()),
        ] {
            accumulate_penalty_hessian(&mut h, p * 10.0);
        }
        Ok(Self {
            smile,
            quotes: quotes.to_vec(),
            rmse,
            min_durrleman_g: min_g,
            sensitivity: IftSystemSensitivity::new(h, jq),
        })
    }
    pub fn vol_and_quote_vega(&self, strike: f64) -> (f64, Vec<f64>) {
        let p = AdSviSmile::new(
            Dual::<5>::from_value(self.smile.forward),
            Dual::<5>::from_value(self.smile.expiry),
            Dual::<5>::variable(self.smile.a, 0),
            Dual::<5>::variable(self.smile.b, 1),
            Dual::<5>::variable(self.smile.rho, 2),
            Dual::<5>::variable(self.smile.m, 3),
            Dual::<5>::variable(self.smile.sigma, 4),
        );
        let y = p.vol(Dual::<5>::from_value(strike));
        (y.val, self.sensitivity.vjp(&y.d))
    }
    pub fn implied_vol_ad<T: Real>(&self, strike: T, quotes: &[T]) -> T {
        let base = [
            self.smile.a,
            self.smile.b,
            self.smile.rho,
            self.smile.m,
            self.smile.sigma,
        ];
        let mut p = perturb_calibrated_params(&self.sensitivity, base, &self.quotes, quotes);
        if T::needs_second_order() {
            let g_p1 = svi_stationarity_grad(
                self.smile.forward,
                self.smile.expiry,
                p,
                &self.quotes,
                quotes,
            );
            let q0: Vec<f64> = self.quotes.iter().map(|q| q.market_vol).collect();
            let g0 = svi_stationarity_grad(
                self.smile.forward,
                self.smile.expiry,
                base,
                &self.quotes,
                &q0,
            );
            let g_corr: [T; 5] = std::array::from_fn(|a| g_p1[a] - g0[a]);
            let delta = solve_ift_hessian(&self.sensitivity, &g_corr);
            p = std::array::from_fn(|a| p[a] - delta[a]);
        }
        AdSviSmile::new(
            T::from_f64(self.smile.forward),
            T::from_f64(self.smile.expiry),
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
        )
        .vol(strike)
    }
    pub fn value_and_quote_vega<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&AdSviSmile<Dual<5>>) -> Dual<5>,
    {
        let p = AdSviSmile::new(
            Dual::from_value(self.smile.forward),
            Dual::from_value(self.smile.expiry),
            Dual::variable(self.smile.a, 0),
            Dual::variable(self.smile.b, 1),
            Dual::variable(self.smile.rho, 2),
            Dual::variable(self.smile.m, 3),
            Dual::variable(self.smile.sigma, 4),
        );
        let out = pricer(&p);
        (out.val, self.sensitivity.vjp(&out.d))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AdEssviSlice<T: Real> {
    pub forward: T,
    pub expiry: T,
    pub theta: T,
    pub rho: T,
    pub psi: T,
}
impl<T: Real> AdEssviSlice<T> {
    pub fn total_variance(&self, strike: T) -> T {
        if self.theta.val() == 0. {
            return T::zero();
        }
        let slice = EssviSlice {
            expiry: self.expiry,
            theta: self.theta,
            rho: self.rho,
            psi: self.psi,
        };
        evaluate_essvi_slice(&slice, (strike / self.forward).ln())
    }
    // Mingone §5.1 interpolates θ, ψ and ρψ at the same time weight.
    fn interpolate(&self, other: &Self, a: T, expiry: T) -> Self {
        let lerp = |x: T, y: T| x * (T::one() - a) + y * a;
        let psi = lerp(self.psi, other.psi);
        let rp = lerp(self.rho * self.psi, other.rho * other.psi);
        Self {
            forward: lerp(self.forward, other.forward),
            expiry,
            theta: lerp(self.theta, other.theta),
            rho: if psi.val() == 0. { T::zero() } else { rp / psi },
            psi,
        }
    }
    pub fn implied_vol(&self, strike: T) -> T {
        (self.total_variance(strike) / self.expiry.max_val(T::from_f64(1e-12)))
            .max_val(T::zero())
            .sqrt()
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct AdEssviSurface<T: Real> {
    pub slices: Vec<AdEssviSlice<T>>,
}
impl<T: Real> AdEssviSurface<T> {
    pub fn try_new(slices: Vec<AdEssviSlice<T>>) -> Result<Self, VolError> {
        if slices.is_empty()
            || slices.iter().any(|s| {
                !s.forward.all_lanes_finite()
                    || s.forward.val() <= 0.0
                    || !s.expiry.all_lanes_finite()
                    || s.expiry.val() <= 0.0
                    || !s.theta.all_lanes_finite()
                    || s.theta.val() < 0.0
                    || !s.psi.all_lanes_finite()
                    || s.psi.val() < 0.0
                    || !s.rho.all_lanes_finite()
                    || s.rho.val().abs() >= 1.0
            })
            || slices
                .windows(2)
                .any(|w| w[1].expiry.val() <= w[0].expiry.val())
        {
            return Err(VolError::InvalidInput);
        }
        Ok(Self { slices })
    }
    pub fn total_variance(&self, expiry: f64, strike: T) -> T {
        if self.slices.is_empty() {
            return T::zero();
        }
        let i = self
            .slices
            .partition_point(|s| s.expiry.val() < expiry)
            .min(self.slices.len().saturating_sub(1));
        if self.slices.len() < 2 || i == 0 {
            return self.slices[0].total_variance(strike);
        }
        let denom = self.slices[i].expiry - self.slices[i - 1].expiry;
        if denom.val().abs() <= 1e-15 {
            return self.slices[i].total_variance(strike);
        }
        let a = ((T::from_f64(expiry) - self.slices[i - 1].expiry) / denom)
            .max_val(T::zero())
            .min_val(T::one());
        self.slices[i - 1]
            .interpolate(&self.slices[i], a, T::from_f64(expiry))
            .total_variance(strike)
    }
    pub fn implied_vol(&self, expiry: f64, strike: T) -> T {
        if expiry <= 0.0 || !expiry.is_finite() {
            return T::zero();
        }
        (self.total_variance(expiry, strike) / T::from_f64(expiry))
            .max_val(T::zero())
            .sqrt()
    }
    /// Conservative eSSVI test: Gatheral–Jacquier bounds, ordered wings and
    /// nonincreasing ψ/θ, plus actual variance spreads at common log(K/F).
    pub fn is_arbitrage_free(&self, k_grid: &[f64]) -> bool {
        if self.slices.is_empty() || k_grid.iter().any(|k| !k.is_finite()) {
            return false;
        }
        let mut previous: Option<EssviSlice> = None;
        for s in &self.slices {
            let b = EssviSlice {
                expiry: s.expiry.val(),
                theta: s.theta.val(),
                rho: s.rho.val(),
                psi: s.psi.val(),
            };
            let d = 1. + b.rho.abs();
            if ![s.forward.val(), b.expiry, b.theta, b.psi, b.rho]
                .iter()
                .all(|x| x.is_finite())
                || s.forward.val() <= 0.
                || b.expiry <= 0.
                || b.theta <= 0.
                || b.psi < 0.
                || b.rho.abs() >= 1.
                || b.psi * d >= 4.
                || b.psi * b.psi * d > 4. * b.theta
            {
                return false;
            }
            if let Some(a) = &previous
                && (b.expiry <= a.expiry
                    || b.theta < a.theta
                    || b.psi / b.theta > a.psi / a.theta
                    || [-1., 1.]
                        .iter()
                        .any(|sign| b.psi * (1. + sign * b.rho) < a.psi * (1. + sign * a.rho)))
            {
                return false;
            }
            for &k in k_grid {
                let w = evaluate_essvi_slice(&b, k);
                if !w.is_finite()
                    || w <= 0.
                    || previous
                        .as_ref()
                        .is_some_and(|a| w < evaluate_essvi_slice(a, k))
                {
                    return false;
                }
            }
            previous = Some(b);
        }
        true
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct CalibratedEssviSurface {
    pub surface: AdEssviSurface<f64>,
    pub quotes: Vec<SmileStrikeQuote>,
    pub sensitivity: ql_ad::IftSystemSensitivity,
}
fn project_quote_levels<T: Real>(
    slices: &[AdEssviSlice<f64>],
    seed: impl Fn(usize, usize, f64) -> T,
) -> Result<Vec<EssviSlice<T>>, MathError> {
    let spec = GlobalEssviSpec {
        expiries: slices.iter().map(|s| T::from_f64(s.expiry)).collect(),
        theta: slices
            .iter()
            .enumerate()
            .map(|(i, s)| seed(i, 0, s.theta))
            .collect(),
        rho: slices
            .iter()
            .enumerate()
            .map(|(i, s)| seed(i, 1, s.rho))
            .collect(),
        psi: slices
            .iter()
            .enumerate()
            .map(|(i, s)| seed(i, 2, s.psi))
            .collect(),
        smooth_order: 16.,
    };
    calibrate_global_essvi(&spec)
        .map(|r| r.slices)
        .map_err(|e| match e {
            GlobalEssviMotError::NonFinite => MathError::NonFiniteEvaluation,
            _ => MathError::MaxIterations,
        })
}

impl CalibratedEssviSurface {
    /// Fit independent smiles in volatility space, then project the fitted
    /// levels. Inconsistent quotes can move materially under projection.
    /// Quote vegas follow the selected projection branches at the fitted levels.
    pub fn calibrate(slices: &[(f64, f64, Vec<SmileStrikeQuote>)]) -> Result<Self, MathError> {
        if slices.is_empty() || slices.windows(2).any(|w| w[1].0 <= w[0].0) {
            return Err(MathError::MaxIterations);
        }
        let mut fitted = Vec::with_capacity(slices.len());
        let n = 3 * slices.len();
        let mut h = DMatrix::zeros(n, n);
        let mut jq = DMatrix::zeros(n, slices.iter().map(|(_, _, qs)| qs.len()).sum());
        let mut quotes = Vec::with_capacity(jq.ncols());
        for (i, (t, f, qs)) in slices.iter().enumerate() {
            if !t.is_finite()
                || *t <= 0.
                || !f.is_finite()
                || *f <= 0.
                || !valid_smile_quotes(qs, 3)
            {
                return Err(MathError::MaxIterations);
            }
            let mut strikes: Vec<_> = qs
                .iter()
                .filter(|q| q.weight > 0.)
                .map(|q| q.strike)
                .collect();
            strikes.sort_by(f64::total_cmp);
            strikes.dedup();
            if strikes.len() < 3 {
                return Err(MathError::Singular);
            }
            let quote_offset = quotes.len();
            quotes.extend_from_slice(qs);
            // Common weight scaling must not change the absolute LM stopping test.
            let scale = qs.iter().map(|q| q.weight).fold(0., f64::max);
            let scaled: Vec<_> = qs
                .iter()
                .map(|&q| SmileStrikeQuote {
                    weight: q.weight / scale,
                    ..q
                })
                .collect();
            let qs = scaled.as_slice();
            let atm = qs.iter().map(|q| q.weight * q.market_vol).sum::<f64>()
                / qs.iter().map(|q| q.weight).sum::<f64>();
            let x0 = DVector::from_vec(vec![
                (atm * atm * t).max(1e-8),
                -0.2,
                (0.5 * atm * t.sqrt()).max(1e-8),
            ]);
            let residual = |x: &DVector<f64>| {
                let ad = AdEssviSlice {
                    forward: Dual::<3>::from_value(*f),
                    expiry: Dual::from_value(*t),
                    theta: Dual::variable(x[0].max(1e-10), 0),
                    rho: Dual::variable(x[1].clamp(-0.999, 0.999), 1),
                    psi: Dual::variable(x[2].max(1e-10), 2),
                };
                let mut r = DVector::zeros(qs.len());
                let mut j = DMatrix::zeros(qs.len(), 3);
                fill_weighted_quote_residuals(&mut r, &mut j, qs, |k| ad.implied_vol(k));
                (r, j)
            };
            let x = levenberg_marquardt(x0, residual, 1e-11, 200)?;
            // A fit on a numerical safeguard has no interior IFT derivative.
            if x[0] <= 1e-10 || x[1].abs() >= 0.999 || x[2] <= 1e-10 {
                return Err(MathError::Singular);
            }
            let s = AdEssviSlice {
                forward: *f,
                expiry: *t,
                theta: x[0],
                rho: x[1],
                psi: x[2],
            };
            let ad = AdEssviSlice {
                forward: Dual2::<3>::from_value(*f),
                expiry: Dual2::from_value(*t),
                theta: Dual2::variable(s.theta, 0),
                rho: Dual2::variable(s.rho, 1),
                psi: Dual2::variable(s.psi, 2),
            };
            let off = 3 * i;
            accumulate_weighted_quote_ift(&mut h, &mut jq, off, quote_offset, qs, |k| {
                ad.implied_vol(k)
            });
            let block = h.view((off, off), (3, 3));
            if !block.iter().all(|v| v.is_finite()) {
                return Err(MathError::NonFiniteEvaluation);
            }
            let ev = block.symmetric_eigenvalues();
            if ev.min() <= 64. * f64::EPSILON * ev.max() {
                return Err(MathError::Singular);
            }
            fitted.push(s);
        }
        if !jq.iter().all(|x| x.is_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        let projected = project_quote_levels(&fitted, |_, _, x| x)?;
        let mut sensitivity = IftSystemSensitivity::new(h, jq);
        if fitted
            .iter()
            .zip(&projected)
            .any(|(s, p)| s.theta != p.theta || s.psi != p.psi)
        {
            // Differentiate the projection one source smile at a time.
            let mut dp = DMatrix::zeros(n, n);
            for source in 0..fitted.len() {
                let lifted = project_quote_levels(&fitted, |i, j, x| {
                    if i == source {
                        Dual::<3>::variable(x, j)
                    } else {
                        Dual::from_value(x)
                    }
                })?;
                for (i, s) in lifted.iter().enumerate() {
                    for (j, p) in [s.theta, s.rho, s.psi].iter().enumerate() {
                        for k in 0..3 {
                            dp[(3 * i + j, 3 * source + k)] = p.d[k];
                        }
                    }
                }
            }
            let dv = dp * sensitivity.jacobian_dtheta_dq();
            if !dv.iter().all(|x| x.is_finite()) {
                return Err(MathError::NonFiniteEvaluation);
            }
            sensitivity = IftSystemSensitivity::new(DMatrix::identity(n, n), -dv);
            for (s, p) in fitted.iter_mut().zip(projected) {
                s.theta = p.theta;
                s.psi = p.psi;
            }
        }
        Ok(Self {
            surface: AdEssviSurface { slices: fitted },
            quotes,
            sensitivity,
        })
    }
    pub fn vol_and_quote_vega(&self, expiry: f64, strike: f64) -> (f64, Vec<f64>) {
        let n = self.surface.slices.len() * 3;
        if n == 0 {
            return (0.0, Vec::new());
        }
        if self.quotes.is_empty() {
            return (self.surface.implied_vol(expiry, strike).val(), Vec::new());
        }
        let i = self
            .surface
            .slices
            .partition_point(|s| s.expiry < expiry)
            .min(self.surface.slices.len().saturating_sub(1));
        let mut g = vec![0.0; n];
        let value = if self.surface.slices.len() < 2 || i == 0 {
            let s = &self.surface.slices[0];
            let ad = AdEssviSlice {
                forward: Dual::<3>::from_value(s.forward),
                expiry: Dual::<3>::from_value(expiry.max(1e-12)),
                theta: Dual::<3>::variable(s.theta, 0),
                rho: Dual::<3>::variable(s.rho, 1),
                psi: Dual::<3>::variable(s.psi, 2),
            };
            let y = ad.implied_vol(Dual::<3>::from_value(strike));
            g[..3].copy_from_slice(&y.d);
            y.val
        } else {
            let s0 = &self.surface.slices[i - 1];
            let s1 = &self.surface.slices[i];
            let a = ((expiry - s0.expiry) / (s1.expiry - s0.expiry)).clamp(0.0, 1.0);
            let ad0 = AdEssviSlice {
                forward: Dual::<6>::from_value(s0.forward),
                expiry: Dual::<6>::from_value(expiry),
                theta: Dual::<6>::variable(s0.theta, 0),
                rho: Dual::<6>::variable(s0.rho, 1),
                psi: Dual::<6>::variable(s0.psi, 2),
            };
            let ad1 = AdEssviSlice {
                forward: Dual::<6>::from_value(s1.forward),
                expiry: Dual::<6>::from_value(expiry),
                theta: Dual::<6>::variable(s1.theta, 3),
                rho: Dual::<6>::variable(s1.rho, 4),
                psi: Dual::<6>::variable(s1.psi, 5),
            };
            let y = ad0
                .interpolate(&ad1, Dual::from_value(a), ad0.expiry)
                .implied_vol(Dual::<6>::from_value(strike));
            let off = (i - 1) * 3;
            g[off..off + 6].copy_from_slice(&y.d);
            y.val
        };
        (value, self.sensitivity.vjp(&g))
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralLsvGyongyLeverageSpec<T: Real = f64> {
    pub forward: T,
    pub strike: T,
    pub expiry: T,
    pub svi_a: T,
    pub svi_b: T,
    pub svi_rho: T,
    pub svi_m: T,
    pub svi_sigma: T,
    pub dw_dt_atm: T,
    pub heston_v0: T,
    pub heston_theta: T,
    pub heston_kappa: T,
    pub heston_eta: T,
    pub heston_rho: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralLsvGyongyLeverageReport<T: Real = f64> {
    pub implied_vol: T,
    pub dupire_local_vol: T,
    pub conditional_stochastic_vol: T,
    pub gyongy_leverage_ratio: T,
    pub geodesic_implied_vol: T,
    pub local_to_implied_atm_skew_ratio: T,
    pub durrleman_g: T,
}

pub fn evaluate_gatheral_gyongy_lsv_leverage<T: Real>(
    s: &GatheralLsvGyongyLeverageSpec<T>,
) -> GatheralLsvGyongyLeverageReport<T> {
    let y = (s.strike / s.forward).ln();
    let z = y - s.svi_m;
    let root = (z * z + s.svi_sigma * s.svi_sigma).sqrt();
    let w = s.svi_a + s.svi_b * (s.svi_rho * z + root);
    let w0 = s.svi_a
        + s.svi_b * (-s.svi_rho * s.svi_m + (s.svi_m * s.svi_m + s.svi_sigma * s.svi_sigma).sqrt());
    let wp = s.svi_b * (s.svi_rho + z / root);
    let wpp = s.svi_b * s.svi_sigma * s.svi_sigma / (root * root * root);
    let g = (T::one() - y * wp / (w.max_val(T::from_f64(1e-12)) * 2.0)).powf(2.0)
        - wp * wp / 4.0 * (T::one() / w.max_val(T::from_f64(1e-12)) + 0.25)
        + wpp * 0.5;
    let dw = s.dw_dt_atm * w / w0.max_val(T::from_f64(1e-12));
    let loc = (dw / g.max_val(T::from_f64(1e-8)))
        .max_val(T::from_f64(1e-12))
        .sqrt();

    let lam = s.heston_kappa;
    let t = s.expiry.max_val(T::from_f64(1e-10));
    let ev = (-lam * t).exp();
    let bv = s.heston_theta + (s.heston_v0 - s.heston_theta) * ev;
    let bw = s.heston_theta * t
        + (s.heston_v0 - s.heston_theta) * t * crate::normal_sabr::decay_ratio(lam * t);
    let first = t * crate::normal_sabr::decay_moment2(lam * t);
    let second = t * t * crate::normal_sabr::integrated_decay_square(lam * t);
    let hv = bv
        * (s.heston_rho * s.heston_eta * first / bw.max_val(T::from_f64(1e-12)) * (y + bw * 0.5)
            + s.heston_eta * s.heston_eta * (T::one() - s.heston_rho * s.heston_rho) * second
                / (bw * 2.0).max_val(T::from_f64(1e-12))
                * (y * y / bw.max_val(T::from_f64(1e-12)) - T::one()))
        .exp();
    let csv = hv.max_val(T::from_f64(1e-12)).sqrt();
    let imp = (w / t).max_val(T::from_f64(1e-12)).sqrt();
    let nodes = [
        -0.8611363115940526,
        -0.33998104358485626,
        0.33998104358485626,
        0.8611363115940526,
    ];
    let weights = [
        0.34785484513745385,
        0.6521451548625461,
        0.6521451548625461,
        0.34785484513745385,
    ];
    let loc_at = |yy: T| -> T {
        let zz = yy - s.svi_m;
        let rr = (zz * zz + s.svi_sigma * s.svi_sigma).sqrt();
        let ww = s.svi_a + s.svi_b * (s.svi_rho * zz + rr);
        let w1 = s.svi_b * (s.svi_rho + zz / rr);
        let w2 = s.svi_b * s.svi_sigma * s.svi_sigma / (rr * rr * rr);
        let gd = (T::one() - yy * w1 / (ww.max_val(T::from_f64(1e-12)) * 2.0)).powf(2.0)
            - w1 * w1 / 4.0 * (T::one() / ww.max_val(T::from_f64(1e-12)) + 0.25)
            + w2 * 0.5;
        (s.dw_dt_atm * ww / w0.max_val(T::from_f64(1e-12)) / gd.max_val(T::from_f64(1e-8)))
            .max_val(T::from_f64(1e-12))
            .sqrt()
    };
    let geo_at = |yy: T| -> T {
        let mut inv = T::zero();
        for (&node, &weight) in nodes.iter().zip(weights.iter()) {
            let u_y = yy * T::from_f64(0.5 * (node + 1.0));
            inv += T::from_f64(0.5 * weight) / loc_at(u_y);
        }
        T::one() / inv.max_val(T::from_f64(1e-12))
    };
    let geodesic = if y.val().abs() < 1e-12 {
        loc
    } else {
        geo_at(y)
    };
    // The harmonic chord's ATM derivative is exactly half the local slope.
    let skew_ratio = T::from_f64(2.0);
    GatheralLsvGyongyLeverageReport {
        implied_vol: imp,
        dupire_local_vol: loc,
        conditional_stochastic_vol: csv,
        gyongy_leverage_ratio: loc / csv,
        geodesic_implied_vol: geodesic,
        local_to_implied_atm_skew_ratio: skew_ratio,
        durrleman_g: g,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HestonNandiTsayDccGarchSpec<T: Real = f64> {
    pub spot: T,
    pub strike: T,
    pub daily_risk_free_rate: T,
    pub days_to_maturity: usize,
    pub initial_daily_variance: T,
    pub omega: T,
    pub alpha: T,
    pub beta: T,
    pub gamma_asymmetry: T,
    pub asset1_returns: Vec<T>,
    pub asset2_returns: Vec<T>,
    pub dcc_a: T,
    pub dcc_b: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonNandiTsayDccGarchReport<T: Real = f64> {
    pub garch_persistence: T,
    pub long_run_annualized_vol: T,
    pub martingale_mgf_error: T,
    pub heston_nandi_call_price: T,
    pub heston_nandi_put_price: T,
    pub symmetric_garch_call_price: T,
    pub leverage_skew_impact: T,
    pub terminal_dcc_correlation: T,
    pub max_dcc_correlation: T,
    pub min_dcc_correlation: T,
}
type C<T> = (T, T);
fn c_add<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    (a.0 + b.0, a.1 + b.1)
}
fn c_sub<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    (a.0 - b.0, a.1 - b.1)
}
fn c_mul<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn c_scale<T: Real>(a: C<T>, x: T) -> C<T> {
    (a.0 * x, a.1 * x)
}
fn c_div<T: Real>(a: C<T>, b: C<T>) -> C<T> {
    let scale = b.0.val().abs().max(b.1.val().abs());
    let (x, y) = (b.0 / scale, b.1 / scale);
    let den = x * x + y * y;
    let (re, im) = (a.0 / scale, a.1 / scale);
    ((re * x + im * y) / den, (im * x - re * y) / den)
}
fn c_ln<T: Real>(z: C<T>) -> C<T> {
    let scale = z.0.val().abs().max(z.1.val().abs());
    let x = z.0 / scale;
    let y = z.1 / scale;
    let mag = (x * x + y * y).ln() * 0.5 + scale.ln();
    let arg = if z.0.val().abs() >= z.1.val().abs() {
        let a = (z.1 / z.0).atan();
        if z.0.val().is_sign_negative() {
            a + std::f64::consts::PI.copysign(z.1.val())
        } else {
            a
        }
    } else {
        T::from_f64(std::f64::consts::FRAC_PI_2.copysign(z.1.val())) - (z.0 / z.1).atan()
    };
    (mag, arg)
}
fn c_exp<T: Real>(z: C<T>) -> C<T> {
    let e = z.0.exp();
    (e * z.1.cos(), e * z.1.sin())
}

fn heston_nandi_ab<T: Real>(
    s: &HestonNandiTsayDccGarchSpec<T>,
    gamma_star: T,
    phi: C<T>,
) -> (C<T>, C<T>) {
    let mut a = (T::zero(), T::zero());
    let mut b = (T::zero(), T::zero());
    let one = (T::one(), T::zero());
    let phi_minus_gamma = c_sub(phi, (gamma_star, T::zero()));
    let half_pmg_sq = c_scale(c_mul(phi_minus_gamma, phi_minus_gamma), T::from_f64(0.5));
    let first = c_sub(
        c_scale(phi, gamma_star - T::from_f64(0.5)),
        (T::from_f64(0.5) * gamma_star * gamma_star, T::zero()),
    );
    let phi_r = c_scale(phi, s.daily_risk_free_rate);
    for _ in 0..s.days_to_maturity.max(1) {
        let den = c_sub(one, c_scale(b, T::from_f64(2.0) * s.alpha));
        let term = c_div(half_pmg_sq, den);
        let b_next = c_add(c_add(first, c_scale(b, s.beta)), term);
        let a_next = c_add(
            a,
            c_sub(
                c_add(phi_r, c_scale(b_next, s.omega)),
                c_scale(c_ln(den), T::from_f64(0.5)),
            ),
        );
        b = b_next;
        a = a_next;
    }
    (a, b)
}

fn hn_characteristic<T: Real>(
    s: &HestonNandiTsayDccGarchSpec<T>,
    gamma: T,
    phi: C<T>,
    spot_ln: T,
) -> C<T> {
    let (a, b) = heston_nandi_ab(s, gamma, phi);
    c_exp(c_add(
        c_scale(phi, spot_ln),
        c_add(a, c_scale(b, s.initial_daily_variance)),
    ))
}

fn hn_call<T: Real>(s: &HestonNandiTsayDccGarchSpec<T>, gamma: T) -> (T, (C<T>, C<T>)) {
    const NODES: [f64; 24] = [
        -0.9951872199970213,
        -0.9747285559713095,
        -0.9382745520027328,
        -0.8864155270044011,
        -0.820001985973903,
        -0.7401241915785544,
        -0.6480936519369755,
        -0.5454214713888396,
        -0.4337935076260452,
        -0.3150426796961634,
        -0.1911188674736163,
        -0.06405689286260563,
        0.06405689286260563,
        0.1911188674736163,
        0.3150426796961634,
        0.4337935076260452,
        0.5454214713888396,
        0.6480936519369755,
        0.7401241915785544,
        0.820001985973903,
        0.8864155270044011,
        0.9382745520027328,
        0.9747285559713095,
        0.9951872199970213,
    ];
    const WEIGHTS: [f64; 24] = [
        0.012341229799987334,
        0.028531388628933813,
        0.044277438817419676,
        0.05929858491543666,
        0.07334648141108027,
        0.08619016153195322,
        0.0976186521041139,
        0.10744427011596562,
        0.11550566805372561,
        0.12167047292780335,
        0.12583745634682839,
        0.12793819534675224,
        0.12793819534675224,
        0.12583745634682839,
        0.12167047292780335,
        0.11550566805372561,
        0.10744427011596562,
        0.0976186521041139,
        0.08619016153195322,
        0.07334648141108027,
        0.05929858491543666,
        0.044277438817419676,
        0.028531388628933813,
        0.012341229799987334,
    ];
    let klog = s.strike.ln();
    let spot_ln = s.spot.ln();
    let (a1, b1) = heston_nandi_ab(s, gamma, (T::one(), T::zero()));
    let m1 = c_exp(c_add(
        c_scale((T::one(), T::zero()), spot_ln),
        c_add(a1, c_scale(b1, s.initial_daily_variance)),
    ));
    let mut p1 = T::from_f64(0.5);
    let mut p2 = T::from_f64(0.5);
    for j in 0..24 {
        let u = T::from_f64(20.0 * (NODES[j] + 1.0));
        let wt = T::from_f64(20.0 * WEIGHTS[j]);
        let phase = c_exp((T::zero(), -u * klog));
        let den = (T::zero(), u);
        let c2 = c_div(
            c_mul(phase, hn_characteristic(s, gamma, (T::zero(), u), spot_ln)),
            den,
        );
        let c1 = c_div(
            c_mul(
                phase,
                c_div(hn_characteristic(s, gamma, (T::one(), u), spot_ln), m1),
            ),
            den,
        );
        p1 += wt * c1.0 / T::from_f64(std::f64::consts::PI);
        p2 += wt * c2.0 / T::from_f64(std::f64::consts::PI);
    }
    let price = s.spot * p1
        - s.strike
            * (-T::from_f64(s.days_to_maturity.max(1) as f64) * s.daily_risk_free_rate).exp()
            * p2;
    (price, (a1, b1))
}

pub fn evaluate_heston_nandi_and_tsay_dcc_garch<T: Real>(
    s: &HestonNandiTsayDccGarchSpec<T>,
) -> HestonNandiTsayDccGarchReport<T> {
    let n = s.days_to_maturity.max(1);
    let pers = s.beta + s.alpha * s.gamma_asymmetry * s.gamma_asymmetry;
    let lr = (T::from_f64(252.0) * (s.omega + s.alpha)
        / (T::one() - pers).max_val(T::from_f64(1e-8)))
    .sqrt();
    let (call, (a1, b1)) = hn_call(s, s.gamma_asymmetry);
    let (sym, _) = hn_call(s, T::zero());
    let n_t = T::from_f64(n as f64);
    let put = call - s.spot + s.strike * (-n_t * s.daily_risk_free_rate).exp();
    let martingale_mgf_error = b1.0.abs() + (a1.0 - n_t * s.daily_risk_free_rate).abs();
    let m = s.asset1_returns.len().min(s.asset2_returns.len());
    let mut h1 = s.initial_daily_variance;
    let mut h2 = s.initial_daily_variance;
    let mut es = Vec::with_capacity(m);
    let mut cross = T::zero();
    let mut ss1 = T::zero();
    let mut ss2 = T::zero();
    for i in 0..m {
        let e1 = s.asset1_returns[i] / h1.max_val(T::from_f64(1e-12)).sqrt();
        let e2 = s.asset2_returns[i] / h2.max_val(T::from_f64(1e-12)).sqrt();
        es.push((e1, e2));
        cross += e1 * e2;
        ss1 += e1 * e1;
        ss2 += e2 * e2;
        h1 = s.omega
            + s.alpha * (s.asset1_returns[i] - s.gamma_asymmetry * h1.sqrt()).powf(2.0)
            + s.beta * h1;
        h2 = s.omega
            + s.alpha * (s.asset2_returns[i] - s.gamma_asymmetry * h2.sqrt()).powf(2.0)
            + s.beta * h2;
    }
    let rho_bar = if m > 0 {
        cross / (ss1 * ss2).max_val(T::from_f64(1e-12)).sqrt()
    } else {
        T::zero()
    };
    let a = s.dcc_a.max_val(T::zero());
    let b = s.dcc_b.max_val(T::zero());
    let mut q11 = T::one();
    let mut q22 = T::one();
    let mut q12 = rho_bar;
    let mut max = T::from_f64(-1.);
    let mut min = T::from_f64(1.);
    for &(e1, e2) in &es {
        q11 = (T::one() - a - b) + a * e1 * e1 + b * q11;
        q22 = (T::one() - a - b) + a * e2 * e2 + b * q22;
        q12 = (T::one() - a - b) * rho_bar + a * e1 * e2 + b * q12;
        let rr = (q12 / (q11 * q22).max_val(T::from_f64(1e-12)).sqrt())
            .max_val(T::from_f64(-0.999999))
            .min_val(T::from_f64(0.999999));
        max = max.max_val(rr);
        min = min.min_val(rr);
    }
    let term = if m > 0 {
        q12 / (q11 * q22).max_val(T::from_f64(1e-12)).sqrt()
    } else {
        rho_bar
    };
    HestonNandiTsayDccGarchReport {
        garch_persistence: pers,
        long_run_annualized_vol: lr,
        martingale_mgf_error,
        heston_nandi_call_price: call,
        heston_nandi_put_price: put,
        symmetric_garch_call_price: sym,
        leverage_skew_impact: call - sym,
        terminal_dcc_correlation: term,
        max_dcc_correlation: max,
        min_dcc_correlation: min,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralDemeterfiCorridorVarianceSkewSpec<T: Real = f64> {
    pub forward: T,
    pub maturity: T,
    pub atm_vol: T,
    pub atm_skew: T,
    pub smile_curvature: T,
    pub corridor_lower_strike: T,
    pub corridor_upper_strike: T,
    pub sampling_steps_n: usize,
    pub vol_of_vol_eta: T,
    pub lsv_mixing_weight: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct GatheralDemeterfiCorridorVarianceSkewReport<T: Real = f64> {
    pub full_variance_swap_strike_var: T,
    pub full_variance_swap_fair_vol: T,
    pub smile_convexity_uplift_var: T,
    pub corridor_variance_swap_strike_var: T,
    pub corridor_occupancy_probability: T,
    pub discrete_sampling_convexity_correction: T,
    pub gatheral_dupire_atm_local_vol_skew: T,
    pub lsv_effective_forward_skew: T,
}
pub fn evaluate_gatheral_demeterfi_corridor_variance_and_skew<T: Real>(
    s: &GatheralDemeterfiCorridorVarianceSkewSpec<T>,
) -> GatheralDemeterfiCorridorVarianceSkewReport<T> {
    const X: [f64; 16] = [
        -0.9894009349916499,
        -0.9445750230732326,
        -0.8656312023878318,
        -0.755404408355003,
        -0.6178762444026438,
        -0.45801677765722737,
        -0.2816035507792589,
        -0.09501250983763744,
        0.09501250983763744,
        0.2816035507792589,
        0.45801677765722737,
        0.6178762444026438,
        0.755404408355003,
        0.8656312023878318,
        0.9445750230732326,
        0.9894009349916499,
    ];
    const W: [f64; 16] = [
        0.027152459411754096,
        0.062253523938647894,
        0.09515851168249279,
        0.12462897125553388,
        0.14959598881657674,
        0.16915651939500254,
        0.18260341504492358,
        0.1894506104550685,
        0.1894506104550685,
        0.18260341504492358,
        0.16915651939500254,
        0.14959598881657674,
        0.12462897125553388,
        0.09515851168249279,
        0.062253523938647894,
        0.027152459411754096,
    ];
    let f = s.forward.max_val(T::from_f64(1e-8));
    let t = s.maturity.max_val(T::from_f64(1e-8));
    let sqrt_t = t.sqrt();
    let vol = s.atm_vol.max_val(T::from_f64(1e-8));
    let uplift = (s.smile_curvature.abs() + s.atm_skew * s.atm_skew) * 0.5;
    let k0 = s.corridor_lower_strike.max_val(T::from_f64(1e-8));
    let k1 = s.corridor_upper_strike.max_val(k0 + T::from_f64(1e-8));
    let integrate_otm_strip = |a: T, b: T| -> T {
        let mut total = T::zero();
        let integrate = |lo: T, hi: T, is_put: bool| -> T {
            if hi.val() <= lo.val() {
                return T::zero();
            }
            let mid = (lo + hi) / T::from_f64(2.0);
            let half = (hi - lo) / T::from_f64(2.0);
            let mut acc = T::zero();
            for n in 0..16 {
                let k = mid + half * T::from_f64(X[n]);
                let lk = (f / k).ln();
                let log_kf = -lk;
                let smile = (s.atm_vol + s.atm_skew * log_kf + s.smile_curvature * log_kf * log_kf)
                    .max_val(T::from_f64(1e-6));
                let vsqrt = smile * sqrt_t;
                let d1 = (lk + T::from_f64(0.5) * vsqrt * vsqrt) / vsqrt;
                let d2 = d1 - vsqrt;
                let q = if is_put {
                    k * (-d2).norm_cdf() - f * (-d1).norm_cdf()
                } else {
                    f * d1.norm_cdf() - k * d2.norm_cdf()
                };
                acc += T::from_f64(W[n]) * q / (k * k);
            }
            acc * half
        };
        let f_hi = b.min_val(f);
        total += integrate(a, f_hi, true);
        total += integrate(f.max_val(a), b, false);
        total * T::from_f64(2.0) / t
    };
    let corridor_var = integrate_otm_strip(k0, k1);
    let full_var = integrate_otm_strip(f * T::from_f64(0.25), f * T::from_f64(2.5));
    let d2_at = |k: T| {
        let lk = (f / k).ln();
        let log_kf = -lk;
        let sv = (s.atm_vol + s.atm_skew * log_kf + s.smile_curvature * log_kf * log_kf)
            .max_val(T::from_f64(1e-6));
        (lk - T::from_f64(0.5) * sv * sv * t) / (sv * sqrt_t)
    };
    let d2_lo = d2_at(k0);
    let d2_hi = d2_at(k1);
    let occ = (d2_lo.norm_cdf() - d2_hi.norm_cdf())
        .max_val(T::zero())
        .min_val(T::one());
    let corr = (vol * vol * t) / (s.sampling_steps_n.max(1) as f64) * 0.5;
    GatheralDemeterfiCorridorVarianceSkewReport {
        full_variance_swap_strike_var: full_var,
        full_variance_swap_fair_vol: full_var.sqrt(),
        smile_convexity_uplift_var: uplift,
        corridor_variance_swap_strike_var: corridor_var,
        corridor_occupancy_probability: occ,
        discrete_sampling_convexity_correction: corr,
        gatheral_dupire_atm_local_vol_skew: s.atm_skew * 2.0,
        lsv_effective_forward_skew: s.atm_skew * (T::one() - s.lsv_mixing_weight)
            + s.vol_of_vol_eta * s.lsv_mixing_weight,
    }
}
