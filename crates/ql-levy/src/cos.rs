use crate::{LevyModel, QlError};
use ql_ad::Real;
use ql_instruments::OptionType;

fn coeff_put<T: Real>(a: T, b: T, n: usize, om: T) -> T {
    let c = a;
    let d = b.min_val(T::zero());
    if d.val() <= c.val() {
        return T::zero();
    }
    let angle = om * (d - a);
    let psi = if n == 0 { d - c } else { angle.sin() / om };
    let chi = (d.exp() * (angle.cos() + om * angle.sin()) - c.exp()) / (T::one() + om * om);
    (psi - chi) * 2.0 / (b - a)
}

#[allow(clippy::too_many_arguments)]
pub fn cos_levy_price<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> T {
    cos_levy_price_strip(
        model,
        spot,
        &[strike],
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )[0]
}

#[allow(clippy::too_many_arguments)]
pub fn cos_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Vec<T> {
    try_cos_levy_price_strip(
        model,
        spot,
        strikes,
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )
    .expect("invalid COS pricing inputs")
}

#[allow(clippy::too_many_arguments)]
pub fn try_cos_levy_price<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Result<T, QlError> {
    Ok(try_cos_levy_price_strip(
        model,
        spot,
        &[strike],
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )?[0])
}

#[allow(clippy::too_many_arguments)]
pub fn try_cos_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Result<Vec<T>, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        crate::fft::validate_fft_inputs(spot, strikes, rate, div_yield, expiry)?;
        if expiry.val() > 0.0 && !(1..=65_536).contains(&n_terms) {
            return Err(QlError::InvalidArgument("COS requires 1..=65536 terms"));
        }
        if model.exponential_moment_is_finite(1.0)? == Some(false) {
            return Err(QlError::InvalidArgument("Levy process has no stock moment"));
        }
        if strikes.is_empty() {
            return Ok(Vec::new());
        }
        if expiry.val() <= 0.0 {
            let intrinsic = crate::intrinsic_strip(spot, strikes, option_type);
            if intrinsic.iter().any(|p| !p.all_lanes_finite()) {
                return Err(QlError::InvalidArgument("non-finite COS intrinsic price"));
            }
            return Ok(intrinsic);
        }
        let (c1, c2, c4) = model.cumulants(rate, div_yield, expiry);
        if [c1, c2, c4].iter().any(|x| !x.all_lanes_finite()) || c2.val() < 0.0 {
            return Err(QlError::InvalidArgument("invalid COS cumulants"));
        }
        let width = T::from_f64(12.0) * (c2 + c4.max_val(T::zero()).sqrt()).sqrt();
        if width.val() < 1e-12 {
            let forward = spot * ((rate - div_yield) * expiry).exp();
            let discount = (-rate * expiry).exp();
            if !forward.all_lanes_finite() || !discount.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite COS forward or discount",
                ));
            }
            let prices: Vec<T> = strikes
                .iter()
                .map(|&k| discount * crate::intrinsic_value(forward, k, option_type))
                .collect();
            if prices.iter().any(|p| !p.all_lanes_finite()) {
                return Err(QlError::InvalidArgument("non-finite COS price"));
            }
            return Ok(prices);
        }
        // One grid covers every strike-shifted density and the exercise boundary.
        // Moving endpoints stay in T so the discretization has consistent Greeks.
        let mut a = T::zero();
        let mut b = T::zero();
        for &k in strikes {
            let center = spot.ln() - k.ln() + c1;
            a = a.min_val(center - width);
            b = b.max_val(center + width);
        }
        let w = b - a;
        // Preserve the requested frequency resolution when the union is wider.
        let required = (n_terms as f64 * (w / (width * 2.0)).val()).ceil();
        if !required.is_finite() || required > 65_536.0 {
            return Err(QlError::InvalidArgument(
                "COS union grid exceeds 65536 terms",
            ));
        }
        let count = (required as usize).max(n_terms);
        if count
            .checked_mul(strikes.len())
            .is_none_or(|work| work > 16_777_216)
        {
            return Err(QlError::InvalidArgument("COS strip work limit exceeded"));
        }
        let drift = rate - div_yield + model.martingale_compensator();
        if !drift.all_lanes_finite() {
            return Err(QlError::InvalidArgument("non-finite COS drift"));
        }
        let mut terms = Vec::with_capacity(count);
        for n in 0..count {
            let u = T::from_f64(n as f64 * std::f64::consts::PI) / w;
            let (re, im) = model.char_exponent(u);
            let amp = (re * expiry).exp();
            let phase = (im + u * drift) * expiry;
            terms.push((
                u,
                amp * phase.cos(),
                amp * phase.sin(),
                coeff_put(a, b, n, u),
            ));
        }
        let df_r = (-rate * expiry).exp();
        let spot_df_q = spot * (-div_yield * expiry).exp();
        let prices: Vec<T> = strikes
            .iter()
            .map(|&k| {
                let x0 = spot.ln() - k.ln();
                let delta = T::from_f64(std::f64::consts::PI) * (x0 - a) / w;
                let delta_re = delta.cos();
                let delta_im = delta.sin();
                let mut phase_re = T::one();
                let mut phase_im = T::zero();
                let mut sum = T::zero();
                for (n, &(u, pr, pi, coeff)) in terms.iter().enumerate() {
                    if n != 0 {
                        if n % 64 == 0 {
                            let phase = u * (x0 - a);
                            phase_re = phase.cos();
                            phase_im = phase.sin();
                        } else {
                            let next_re = phase_re * delta_re - phase_im * delta_im;
                            phase_im = phase_re * delta_im + phase_im * delta_re;
                            phase_re = next_re;
                        }
                    }
                    let term = (pr * phase_re - pi * phase_im) * coeff;
                    sum += if n == 0 { term * 0.5 } else { term };
                }
                let put = k * df_r * sum;
                if option_type.is_call() {
                    put + spot_df_q - k * df_r
                } else {
                    put
                }
            })
            .collect();
        if prices.iter().any(|p| !p.all_lanes_finite()) {
            return Err(QlError::InvalidArgument("non-finite COS price"));
        }
        Ok(prices)
    })
}

#[cfg(test)]
mod tape_rollback_and_lane_tests {
    use super::*;
    use crate::{
        BlackScholesLevy, ContTankovBatesSvjPideSpec, CtmcSvHestonBatesParams, MertonJumpDiffusion,
        OccupationContractKind, ProjAsianSpec, ProjBarrierSide, ProjOccupationSpec,
        ProjSplineOrder, price_aproj_arithmetic_asian, price_ctmc_proj_sv_arithmetic_asian,
        price_proj_geometric_asian, price_proj_occupation, project_levy_transition_density,
        try_carr_madan_fft_levy_price_strip,
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };
    use ql_ad::{Dual, TapeScope, TapeVar};

    #[test]
    fn levy_fallible_apis_reject_nonfinite_ad_lanes_and_rollback_tape() {
        let mut bad_spot = Dual::<1>::variable(100.0, 0);
        bad_spot.d[0] = f64::NAN;
        let bs_d = BlackScholesLevy {
            sigma: Dual::<1>::from_value(0.2),
        };
        let k_d = Dual::<1>::from_value(100.0);
        let r_d = Dual::<1>::from_value(0.02);
        let q_d = Dual::<1>::from_value(0.0);
        let t_d = Dual::<1>::from_value(1.0);
        assert!(
            try_cos_levy_price(&bs_d, bad_spot, k_d, r_d, q_d, t_d, OptionType::Call, 64).is_err()
        );
        assert!(
            try_carr_madan_fft_levy_price_strip(
                &bs_d,
                bad_spot,
                &[k_d],
                r_d,
                q_d,
                t_d,
                OptionType::Call,
                8,
                1.5,
            )
            .is_err()
        );
        let merton_d = MertonJumpDiffusion {
            sigma: Dual::<1>::from_value(0.2),
            lambda_j: Dual::<1>::from_value(0.5),
            mu_j: Dual::<1>::from_value(-0.05),
            delta_j: Dual::<1>::from_value(0.1),
        };
        assert!(
            merton_d
                .try_merton_series_price(bad_spot, k_d, r_d, q_d, t_d, OptionType::Call, 64)
                .is_err()
        );
        let mut bad_sigma = Dual::<1>::from_value(0.2);
        bad_sigma.d[0] = f64::INFINITY;
        assert!(
            project_levy_transition_density(
                &BlackScholesLevy { sigma: bad_sigma },
                r_d,
                q_d,
                t_d,
                6,
                ProjSplineOrder::Cubic,
            )
            .is_err()
        );

        // TapeVar late-failure rollback checks across COS, FFT, Merton/Bates, and PROJ.
        let guard = TapeScope::guard_with_capacity(4096);
        let s_tv = TapeScope::with_active(|t| t.input(100.0));
        let k_tv = TapeScope::with_active(|t| t.input(100.0));
        let r_tv = TapeScope::with_active(|t| t.input(0.02));
        let q_tv = TapeScope::with_active(|t| t.input(0.0));
        let t_tv = TapeScope::with_active(|t| t.input(1.0));
        let sig_tv = TapeScope::with_active(|t| t.input(0.2));
        let bs_tv = BlackScholesLevy { sigma: sig_tv };

        let snap = TapeScope::with_active(|t| t.len());
        // COS: strike span far wider than 65536-term union limit fails after recording a, b, w.
        assert!(
            try_cos_levy_price_strip(
                &bs_tv,
                s_tv,
                &[TapeVar::from_f64(1e-100), TapeVar::from_f64(1e100)],
                r_tv,
                q_tv,
                t_tv,
                OptionType::Call,
                1024,
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        // Carr-Madan FFT: huge strike outside interpolation stencil / overflow fails cleanly.
        assert!(
            try_carr_madan_fft_levy_price_strip(
                &bs_tv,
                s_tv,
                &[TapeVar::from_f64(1e200)],
                r_tv,
                q_tv,
                t_tv,
                OptionType::Call,
                8,
                1.5,
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        // Merton: work budget 1 exhausted after recording jump_moment, mean, mode weight.
        let merton_tv = MertonJumpDiffusion {
            sigma: sig_tv,
            lambda_j: TapeVar::from_f64(2.0),
            mu_j: TapeVar::from_f64(-0.05),
            delta_j: TapeVar::from_f64(0.1),
        };
        assert!(
            merton_tv
                .try_merton_series_price(s_tv, k_tv, r_tv, q_tv, t_tv, OptionType::Call, 1)
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        // Bates: unrepresentable jump moment fails after computing exp on tape.
        let bates_bad = ContTankovBatesSvjPideSpec {
            spot: s_tv,
            strike: k_tv,
            maturity: t_tv,
            risk_free_rate: r_tv,
            dividend_yield: q_tv,
            v0: TapeVar::from_f64(0.04),
            kappa: TapeVar::from_f64(1.5),
            theta: TapeVar::from_f64(0.04),
            sigma_v: TapeVar::from_f64(0.3),
            rho: TapeVar::from_f64(-0.5),
            jump_intensity_lambda: TapeVar::from_f64(0.5),
            jump_mean_mu_j: TapeVar::from_f64(1000.0),
            jump_std_sigma_j: sig_tv,
        };
        assert!(try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&bates_bad).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        // PROJ: zero-variance model fails AFTER computing cumulants on active tape.
        let zero_bs = BlackScholesLevy {
            sigma: TapeScope::with_active(|t| t.input(0.0)),
        };
        let snap_proj = TapeScope::with_active(|t| t.len());
        assert!(
            project_levy_transition_density(&zero_bs, r_tv, q_tv, t_tv, 6, ProjSplineOrder::Cubic)
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
        let occ_spec = ProjOccupationSpec {
            spot: s_tv,
            strike: k_tv,
            barrier: TapeVar::from_f64(90.0),
            rate: r_tv,
            div_yield: q_tv,
            expiry: t_tv,
            option_type: OptionType::Call,
            barrier_side: ProjBarrierSide::Down,
            contract_kind: OccupationContractKind::FadeOut,
            knock_in: false,
            monitoring_dates: 4,
            grid_power: 6,
            spline_order: ProjSplineOrder::Cubic,
        };
        assert!(price_proj_occupation(&zero_bs, &occ_spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
        let asian_spec = ProjAsianSpec {
            spot: s_tv,
            strike: k_tv,
            rate: r_tv,
            div_yield: q_tv,
            expiry: t_tv,
            option_type: OptionType::Call,
            monitoring_dates: 4,
            grid_power: 6,
            include_spot_in_average: false,
        };
        assert!(price_aproj_arithmetic_asian(&zero_bs, &asian_spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
        assert!(price_proj_geometric_asian(&zero_bs, &asian_spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
        let sv_bad = CtmcSvHestonBatesParams::heston(
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.3),
            TapeVar::from_f64(1.0), // invalid |rho| == 1
            8,
        );
        assert!(price_ctmc_proj_sv_arithmetic_asian(&sv_bad, &asian_spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);

        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }
}
