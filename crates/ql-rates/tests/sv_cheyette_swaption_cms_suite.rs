//! Comprehensive verification suite for SV-Cheyette (`Cheyette-Heston`) swaption smile,
//! 1-/2-pass IFT calibration, 2D HV-ADI PDE Bermudan & CMS/CMS-spread engines,
//! Andersen-QE Monte Carlo / LSMC cross-checks, and irregular payment-lag TSR transport.

use ql_ad::{ArenaTape, Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{IndexFixings, RateIndex, SwapPayment, SwapValuationDates, YieldTermStructure};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCoupon, IborCouponConvention, IndexMarket, SwapType,
};
use ql_math::brent_solve;
use ql_rates::{
    OptionletModel, RatesError, SvCheyetteAdiConfig, SvCheyetteBermudanSpec,
    SvCheyetteCalibrationConfig, SvCheyetteCalibrationMode, SvCheyetteCmsSpec,
    SvCheyetteEuropeanSwaptionSpec, SvCheyetteModel, SvCheyettePillar, SvCheyetteQeMcConfig,
    SvCheyetteSmileQuote, SwaptionVolQuote, TenorBasisSpreadMode, TenorIborLegCashFlows,
    TenorSwaptionStrikeMode, TenorSwaptionTransport, TenorVolError,
    calibrate_sv_cheyette_swaption_smile, price_sv_cheyette_bermudan_adi,
    price_sv_cheyette_cms_and_spread, price_sv_cheyette_cms_qe_mc,
    price_sv_cheyette_european_swaption, price_sv_cheyette_european_swaption_strip,
    price_sv_cheyette_qe_mc, project_sv_cheyette_swaption,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, Thirty360Convention,
};
use ql_vol::bachelier_price;
use std::sync::Arc;

#[test]
fn projected_normal_smile_keeps_the_cir_correction_under_rate_unit_changes() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.));
    // At kappa = 0 this single coupon has unit loading. The skew -1
    // cancels bond convexity, leaving an independent CIR normal mixture.
    // Its ATM price is phi(0) E[sqrt(integral V dt)] by the CIR Laplace transform.
    let atm = 0.3929236604110479;
    for scale in [1., 1e-10, 1e-16, 1e-25] {
        let sigma = D::variable(1., 0) * scale;
        let m = SvCheyetteModel::new_constant(c(0.), sigma, c(-1.), c(1.5), c(1.), c(0.), 1.);
        let (p, v) = price_sv_cheyette_european_swaption_strip(
            &m,
            &curve,
            c(1. / scale),
            1.,
            &[1., 2.],
            &[c(0.), c(0.5 * scale), c(2.5 * scale)],
            true,
        )
        .unwrap();
        assert_eq!(p.effective_skew_alpha.val, 0.);
        for (price, expected) in v
            .iter()
            .zip([atm, 0.1938932406683552, 0.003358134028632517])
        {
            assert!((price.val - expected).abs() < 3e-12);
        }
        assert!((v[0].d1[0] - atm).abs() < 2e-11);
        assert!(v[0].d2[0][0].abs() < 2e-10);
    }
}

#[test]
fn projected_strike_inside_displaced_support_keeps_price_and_curvature() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.));
    // At either skew sign, this is a put on X=1+alpha*S with strike 2^-48.
    // Conditional on I=integral V dt, log X is N(-2I,4I). References use
    // Black at I=1 and a 55-digit inversion of the CIR Laplace transform.
    for (eps, pv, dk, dkk) in [
        (
            0.,
            8.343583811302283e-71,
            2.084878113554278e-55,
            4.606401644464304e-40,
        ),
        (
            2.,
            5.364804821952216e-22,
            2.250111118069155e-7,
            30_996_530.544_008_73,
        ),
    ] {
        for alpha in [1., -1.] {
            let model = SvCheyetteModel::new_constant(
                c(0.),
                c(2.),
                c(alpha - 1.),
                c(1.),
                c(eps),
                c(0.),
                1.,
            );
            let strike = D::variable((2_f64.powi(-48) - 1.) * alpha, 0);
            let (projection, p) = price_sv_cheyette_european_swaption_strip(
                &model,
                &curve,
                c(1.),
                1.,
                &[1., 2.],
                &[strike, c(-alpha)],
                alpha < 0.,
            )
            .unwrap();
            assert_eq!(projection.effective_skew_alpha.val, alpha);
            for (value, target) in [
                (p[0].val, pv),
                (p[0].d1[0], alpha * dk),
                (p[0].d2[0][0], dkk),
            ] {
                assert!(
                    (value / target - 1.).abs() < 1e-9,
                    "{value:e} vs {target:e}"
                );
            }
            assert_eq!(p[1].into_parts(), D::zero().into_parts());
        }
    }
}

#[test]
fn projected_rate_units_preserve_the_displaced_strike_through_zero_vol_of_vol() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.));
    let scale = 1e-12;
    let strike = D::variable((2_f64.powi(-48) - 1.) * scale, 0);
    let price = |epsilon| {
        let model = SvCheyetteModel::new_constant(
            c(0.),
            c(2. * scale),
            c(1. / scale - 1.),
            c(1.),
            c(epsilon),
            c(0.),
            1.,
        );
        price_sv_cheyette_european_swaption_strip(
            &model,
            &curve,
            c(1. / scale),
            1.,
            &[1., 2.],
            &[strike],
            false,
        )
        .unwrap()
        .1[0]
    };
    let gaussian = price(0.);
    let sv = price(1e-12);
    for (a, b) in [
        (sv.val, gaussian.val),
        (sv.d1[0], gaussian.d1[0]),
        (sv.d2[0][0], gaussian.d2[0][0]),
    ] {
        assert!((a / b - 1.).abs() < 1e-10, "{a:e} vs {b:e}");
    }
}

#[test]
fn projection_keeps_short_intervals_and_rejects_unrepresentable_subdivision_counts() {
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, 0.);
    let model = SvCheyetteModel::new_constant(0., 0.01, -1., 1.5, 0., 0., 1.);
    let t = 1e-16;
    let p = project_sv_cheyette_swaption(&model, &curve, t, &[t, t + 1.]).unwrap();
    assert!((p.effective_normal_vol - 0.01).abs() < 1e-15);
    let t = 1e22;
    assert!(project_sv_cheyette_swaption(&model, &curve, t, &[t, t + 1e8]).is_err());
}

#[derive(Copy, Clone, Debug)]
struct LinearZeroCurve<T: Real = f64> {
    ref_date: Date,
    r0: T,
    slope: f64,
}

impl<T: Real> LinearZeroCurve<T> {
    fn flat(r0: T) -> Self {
        Self {
            ref_date: Date::from_ymd(2025, 1, 2).unwrap(),
            r0,
            slope: 0.0,
        }
    }

    fn upward(r0: T, slope: f64) -> Self {
        Self {
            ref_date: Date::from_ymd(2025, 1, 2).unwrap(),
            r0,
            slope,
        }
    }
}

impl<T: Real> YieldTermStructure<T> for LinearZeroCurve<T> {
    fn reference_date(&self) -> Date {
        self.ref_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t <= 0.0 {
            T::one()
        } else {
            let z = self.r0 + self.slope * t;
            (-z * t).exp()
        }
    }

    fn zero_rate(&self, t: f64) -> T {
        self.r0 + self.slope * t.max(0.0)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        self.r0 + 2.0 * self.slope * t.max(0.0)
    }
}

/// Exact Jamshidian Hull-White 1F European swaption pricer for `f64` verification.
#[allow(clippy::too_many_arguments)]
fn exact_hw1f_jamshidian_swaption<C: YieldTermStructure<f64>>(
    curve: &C,
    kappa: f64,
    sigma: f64,
    notional: f64,
    expiry: f64,
    swap_times: &[f64],
    strike: f64,
    is_payer: bool,
) -> f64 {
    let g = |tau: f64| -> f64 {
        if (kappa * tau).abs() < 1e-7 {
            tau * (1.0 - 0.5 * kappa * tau + (kappa * tau).powi(2) / 6.0)
        } else {
            (1.0 - (-kappa * tau).exp()) / kappa
        }
    };
    let var_x = if (2.0 * kappa * expiry).abs() < 1e-7 {
        sigma * sigma * expiry * (1.0 - kappa * expiry + 2.0 / 3.0 * (kappa * expiry).powi(2))
    } else {
        sigma * sigma * (1.0 - (-2.0 * kappa * expiry).exp()) / (2.0 * kappa)
    };
    let sig_x = var_x.sqrt();
    let p0_t0 = curve.discount_factor(swap_times[0]);
    let b0 = g((swap_times[0] - expiry).max(0.0));
    let m = swap_times.len() - 1;
    let mut coeffs = Vec::with_capacity(m);
    let mut p0_j = Vec::with_capacity(m);
    let mut bj = Vec::with_capacity(m);
    for j in 0..m {
        let tau = swap_times[j + 1] - swap_times[j];
        let c = if j + 1 == m {
            1.0 + strike * tau
        } else {
            strike * tau
        };
        coeffs.push(c);
        p0_j.push(curve.discount_factor(swap_times[j + 1]));
        bj.push(g(swap_times[j + 1] - expiry));
    }
    let f = |x: f64| -> f64 {
        let mut s = -1.0;
        for j in 0..m {
            let db = bj[j] - b0;
            let rel = (p0_j[j] / p0_t0) * (-0.5 * (bj[j] * bj[j] - b0 * b0) * var_x).exp();
            s += coeffs[j] * rel * (-db * x).exp();
        }
        s
    };
    let x_star = brent_solve(f, -2.0, 2.0, 1e-14, 200).unwrap();
    let z_star = x_star / sig_x;
    let omega = if is_payer { 1.0 } else { -1.0 };
    let mut pv = p0_t0 * (-(z_star + b0 * sig_x) * omega).norm_cdf();
    for j in 0..m {
        pv -= coeffs[j] * p0_j[j] * (-(z_star + bj[j] * sig_x) * omega).norm_cdf();
    }
    notional * omega * pv
}

/// Exact analytical displaced-Black / Bachelier call price for independent test verification.
fn ref_displaced_black_call(s0: f64, strike: f64, sig_tot: f64, alpha: f64) -> f64 {
    if alpha.abs() < 1e-11 {
        return bachelier_price(s0, strike, sig_tot, 1.0, 1.0, true);
    }
    let a = alpha.abs();
    let kf = 1.0 + alpha * (strike - s0);
    if kf <= 0.0 {
        return if alpha > 0.0 {
            (s0 - strike).max(0.0)
        } else {
            0.0
        };
    }
    let v = a * sig_tot;
    let d1 = (-kf.ln() + 0.5 * v * v) / v;
    let d2 = d1 - v;
    if alpha > 0.0 {
        (d1.norm_cdf() - kf * d2.norm_cdf()) / a
    } else {
        (kf * (-d2).norm_cdf() - (-d1).norm_cdf()) / a
    }
}

fn central_fd4<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

fn central_fd_hess_diag<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
}

#[test]
fn sv_cheyette_zero_vol_of_vol_matches_hull_white_bachelier_displaced_black_and_parity() {
    let curve = LinearZeroCurve::upward(0.032, 0.0015);
    let notional = 1_000_000.0;

    // 1. Single-period swap (m = 1, b_r = 0, eps_v = 0): Piterbarg displaced-Black projection
    //    is mathematically EXACT for Hull-White Jamshidian for ALL kappa >= 0 and ALL strikes!
    for &kappa in &[0.0_f64, 0.05] {
        let model = SvCheyetteModel::new_constant(kappa, 0.009, 0.0, 1.0, 0.0, 0.0, 10.0);
        let expiry = 2.0;
        let swap_times = vec![2.0, 2.5];
        let proj = project_sv_cheyette_swaption(&model, &curve, expiry, &swap_times).unwrap();
        let s0 = proj.forward_swap_rate;

        for &shift in &[-0.015, -0.005, 0.0, 0.007, 0.020] {
            let k = s0 + shift;
            for &is_payer in &[true, false] {
                let spec = SvCheyetteEuropeanSwaptionSpec {
                    notional,
                    expiry,
                    swap_times: swap_times.clone(),
                    strike: k,
                    is_payer,
                };
                let rep = price_sv_cheyette_european_swaption(&model, &curve, &spec).unwrap();
                let hw_exact = exact_hw1f_jamshidian_swaption(
                    &curve,
                    kappa,
                    0.009,
                    notional,
                    expiry,
                    &swap_times,
                    k,
                    is_payer,
                );
                assert!(
                    (rep.price - hw_exact).abs() < 1e-8,
                    "1-period HW mismatch (kappa={kappa}, shift={shift}, payer={is_payer}): sv={} vs hw={}",
                    rep.price,
                    hw_exact
                );
                assert!((rep.price - rep.displaced_black_price).abs() < 1e-13);
            }
        }
    }

    // 2. Multi-period swap at eps_v = 0: exact Bachelier limit when b_r cancels bond convexity,
    //    exact displaced-Black for positive AND negative effective skew, plus negative-rate curve.
    let swap_5y: Vec<f64> = (0..=5).map(|i| 2.0 + i as f64).collect();
    let probe = SvCheyetteModel::new_constant(0.04, 0.008, 0.0, 1.0, 0.0, 0.0, 10.0);
    let p0 = project_sv_cheyette_swaption(&probe, &curve, 2.0, &swap_5y).unwrap();
    // Choose b_r so alpha_eff == 0 identically (pure Bachelier limit at kappa = 0).
    let probe_k0 = SvCheyetteModel::new_constant(0.0, 0.008, 0.0, 1.0, 0.0, 0.0, 10.0);
    let pk0 = project_sv_cheyette_swaption(&probe_k0, &curve, 2.0, &swap_5y).unwrap();
    let b_cancel = -pk0.bond_convexity_skew * pk0.swap_rate_slope_q0;
    let model_bach = SvCheyetteModel::new_constant(0.0, 0.008, b_cancel, 1.0, 0.0, 0.0, 10.0);
    let p_bach = project_sv_cheyette_swaption(&model_bach, &curve, 2.0, &swap_5y).unwrap();
    assert!(p_bach.effective_skew_alpha.abs() < 1e-12);

    for &shift in &[-0.015, 0.0, 0.015] {
        let k = p_bach.forward_swap_rate + shift;
        let rep = price_sv_cheyette_european_swaption(
            &model_bach,
            &curve,
            &SvCheyetteEuropeanSwaptionSpec {
                notional,
                expiry: 2.0,
                swap_times: swap_5y.clone(),
                strike: k,
                is_payer: true,
            },
        )
        .unwrap();
        let bach_ref = notional
            * p_bach.annuity
            * bachelier_price(
                p_bach.forward_swap_rate,
                k,
                p_bach.effective_normal_vol,
                2.0,
                1.0,
                true,
            );
        assert!(
            (rep.price - bach_ref).abs() < 1e-10,
            "Bachelier limit mismatch: {} vs {}",
            rep.price,
            bach_ref
        );
    }

    // Positive & negative effective skew + put-call parity (< 1e-12) including eps_v > 0.
    for &(b_r, eps_v, rho) in &[
        (20.0, 0.0, 0.0),
        (-25.0, 0.0, 0.0),
        (18.0, 0.65, -0.45),
        (-20.0, 0.55, 0.35),
    ] {
        let mdl = SvCheyetteModel::new_constant(0.04, 0.008, b_r, 1.2, eps_v, rho, 10.0);
        let pr = project_sv_cheyette_swaption(&mdl, &curve, 2.0, &swap_5y).unwrap();
        let strikes: Vec<f64> = [-0.015, -0.005, 0.0, 0.008, 0.018]
            .iter()
            .map(|&d| pr.forward_swap_rate + d)
            .collect();
        let (_, payers) = price_sv_cheyette_european_swaption_strip(
            &mdl, &curve, notional, 2.0, &swap_5y, &strikes, true,
        )
        .unwrap();
        let (_, receivers) = price_sv_cheyette_european_swaption_strip(
            &mdl, &curve, notional, 2.0, &swap_5y, &strikes, false,
        )
        .unwrap();
        for (idx, &k) in strikes.iter().enumerate() {
            let parity =
                (payers[idx] - receivers[idx]) - notional * pr.annuity * (pr.forward_swap_rate - k);
            assert!(
                parity.abs() < 1e-12 * notional * 1e-2,
                "put-call parity violation: {parity} for (b_r={b_r}, eps_v={eps_v}, k={k})"
            );
            if eps_v == 0.0 {
                let db_ref = notional
                    * pr.annuity
                    * ref_displaced_black_call(
                        pr.forward_swap_rate,
                        k,
                        pr.total_normal_variance.sqrt(),
                        pr.effective_skew_alpha,
                    );
                assert!(
                    (payers[idx] - db_ref).abs() < 1e-9,
                    "displaced-Black mismatch: {} vs {}",
                    payers[idx],
                    db_ref
                );
            }
        }
    }

    // Negative interest rate curve S_0 < 0 works smoothly without log-rate singularity.
    let neg_curve = LinearZeroCurve::flat(-0.003);
    let mdl_neg = SvCheyetteModel::new_constant(0.03, 0.006, 10.0, 1.0, 0.45, -0.35, 10.0);
    let p_neg = project_sv_cheyette_swaption(&mdl_neg, &neg_curve, 1.5, &swap_5y).unwrap();
    assert!(p_neg.forward_swap_rate < 0.0);
    let rep_neg = price_sv_cheyette_european_swaption(
        &mdl_neg,
        &neg_curve,
        &SvCheyetteEuropeanSwaptionSpec {
            notional,
            expiry: 1.5,
            swap_times: swap_5y.clone(),
            strike: p_neg.forward_swap_rate,
            is_payer: true,
        },
    )
    .unwrap();
    assert!(rep_neg.price.is_finite() && rep_neg.price > 0.0);

    // 2D HV-ADI at eps_v = 0, b_r = 0 matches exact multi-period Hull-White Jamshidian!
    let adi_cfg = SvCheyetteAdiConfig {
        n_x: 61,
        n_v: 15,
        time_steps_per_year: 24,
        min_time_steps: 24,
        ..Default::default()
    };
    let hw_adi = price_sv_cheyette_bermudan_adi(
        &probe,
        &curve,
        &SvCheyetteBermudanSpec {
            notional,
            exercise_times: vec![2.0],
            swap_times: swap_5y.clone(),
            strike: p0.forward_swap_rate,
            is_payer: true,
        },
        &adi_cfg,
    )
    .unwrap();
    let hw_multi_exact = exact_hw1f_jamshidian_swaption(
        &curve,
        0.04,
        0.008,
        notional,
        2.0,
        &swap_5y,
        p0.forward_swap_rate,
        true,
    );
    let rel_err = (hw_adi.price - hw_multi_exact).abs() / hw_multi_exact;
    assert!(
        rel_err < 2e-3,
        "2D HV-ADI HW limit mismatch: adi={} vs hw_exact={} (rel={rel_err})",
        hw_adi.price,
        hw_multi_exact
    );
}

#[test]
fn sv_cheyette_european_smile_matches_andersen_qe_mc_2d_adi_and_ad_derivatives() {
    let curve = LinearZeroCurve::upward(0.030, 0.0012);
    let notional = 1_000_000.0;
    let expiry = 2.0;
    let swap_times: Vec<f64> = (0..=5).map(|i| expiry + i as f64).collect();

    // Piecewise-constant two-pillar SV-Cheyette model with strong skew and stochastic vol-of-vol.
    let model = SvCheyetteModel::new(
        0.04,
        1.20,
        0.65,
        -0.45,
        vec![
            SvCheyettePillar {
                time: 1.0,
                sigma: 0.0080,
                skew_b: 14.0,
            },
            SvCheyettePillar {
                time: 5.0,
                sigma: 0.0095,
                skew_b: 18.0,
            },
        ],
    );
    let proj = project_sv_cheyette_swaption(&model, &curve, expiry, &swap_times).unwrap();
    let s0 = proj.forward_swap_rate;

    let strikes = vec![s0 - 0.012, s0 - 0.006, s0, s0 + 0.006, s0 + 0.012];
    let (_, riccati_prices) = price_sv_cheyette_european_swaption_strip(
        &model,
        &curve,
        notional,
        expiry,
        &swap_times,
        &strikes,
        true,
    )
    .unwrap();

    let mc_cfg = SvCheyetteQeMcConfig {
        n_paths: 32_768,
        steps_per_year: 32,
        min_steps: 32,
        seed: 202612,
        psi_critical: 1.5,
    };
    let adi_cfg = SvCheyetteAdiConfig {
        n_x: 61,
        n_v: 29,
        time_steps_per_year: 24,
        min_time_steps: 24,
        ..Default::default()
    };

    for (idx, &k) in strikes.iter().enumerate() {
        let berm_spec = SvCheyetteBermudanSpec {
            notional,
            exercise_times: vec![expiry],
            swap_times: swap_times.clone(),
            strike: k,
            is_payer: true,
        };
        let mc_rep = price_sv_cheyette_qe_mc(&model, &curve, &berm_spec, &mc_cfg).unwrap();
        let adi_rep = price_sv_cheyette_bermudan_adi(&model, &curve, &berm_spec, &adi_cfg).unwrap();

        if idx == 2 {
            // Check exact discount-bond martingale reproduction in Andersen-QE MC.
            let exact_df = curve.discount_factor(expiry);
            assert!(
                (mc_rep.discount_bond_prices[0] - exact_df).abs() < 3e-4,
                "MC ZCB martingale drift: {} vs exact {}",
                mc_rep.discount_bond_prices[0],
                exact_df
            );
        }

        let ric = riccati_prices[idx];
        let mc_p = mc_rep.european_prices[0];
        let mc_se = mc_rep.european_std_errors[0];
        let tol_mc = (4.0 * mc_se).max(0.012 * ric.max(500.0));
        assert!(
            (ric - mc_p).abs() < tol_mc,
            "Riccati vs QE-MC mismatch at strike idx={idx} (k={k:.4}): ric={ric:.2}, mc={mc_p:.2}, se={mc_se:.2}"
        );
        let tol_adi = (4.0 * mc_se).max(0.012 * ric.max(500.0));
        assert!(
            (adi_rep.price - ric).abs() < tol_adi,
            "2D HV-ADI vs Riccati mismatch at strike idx={idx} (k={k:.4}): adi={:.2}, ric={ric:.2}",
            adi_rep.price
        );
    }

    // Verify full Dual, Dual2, and TapeVar AD parity on European Riccati-Lewis engine vs 4th-order FD.
    let eval_f64 = |sig: f64, skew: f64, eps: f64, rho: f64, kap: f64, r0: f64| -> f64 {
        let c = LinearZeroCurve::upward(r0, 0.0012);
        let m = SvCheyetteModel::new_constant(kap, sig, skew, 1.2, eps, rho, 5.0);
        price_sv_cheyette_european_swaption(
            &m,
            &c,
            &SvCheyetteEuropeanSwaptionSpec {
                notional,
                expiry,
                swap_times: swap_times.clone(),
                strike: s0 + 0.005,
                is_payer: true,
            },
        )
        .unwrap()
        .price
    };

    let (sig0, skew0, eps0, rho0, kap0, r0) = (0.0085, 15.0, 0.60, -0.40, 0.04, 0.030);
    let c_d = LinearZeroCurve::upward(Dual::<6>::variable(r0, 5), 0.0012);
    let m_d = SvCheyetteModel::new_constant(
        Dual::<6>::variable(kap0, 4),
        Dual::<6>::variable(sig0, 0),
        Dual::<6>::variable(skew0, 1),
        Dual::<6>::from_value(1.2),
        Dual::<6>::variable(eps0, 2),
        Dual::<6>::variable(rho0, 3),
        5.0,
    );
    let jet1 = price_sv_cheyette_european_swaption(
        &m_d,
        &c_d,
        &SvCheyetteEuropeanSwaptionSpec {
            notional: Dual::from_value(notional),
            expiry,
            swap_times: swap_times.clone(),
            strike: Dual::from_value(s0 + 0.005),
            is_payer: true,
        },
    )
    .unwrap()
    .price;

    let fd_grads = [
        central_fd4(|x| eval_f64(x, skew0, eps0, rho0, kap0, r0), sig0, 1e-6),
        central_fd4(|x| eval_f64(sig0, x, eps0, rho0, kap0, r0), skew0, 1e-4),
        central_fd4(|x| eval_f64(sig0, skew0, x, rho0, kap0, r0), eps0, 1e-5),
        central_fd4(|x| eval_f64(sig0, skew0, eps0, x, kap0, r0), rho0, 1e-5),
        central_fd4(|x| eval_f64(sig0, skew0, eps0, rho0, x, r0), kap0, 1e-5),
        central_fd4(|x| eval_f64(sig0, skew0, eps0, rho0, kap0, x), r0, 1e-6),
    ];
    for i in 0..6 {
        let rel = (jet1.d[i] - fd_grads[i]).abs() / fd_grads[i].abs().max(1.0);
        assert!(
            rel < 1e-7,
            "European Dual gradient mismatch idx={i}: ad={} vs fd={}",
            jet1.d[i],
            fd_grads[i]
        );
    }

    // Dual2 Hessian check wrt (sigma, epsilon_v).
    let c_d2 = LinearZeroCurve::upward(Dual2::<2>::from_value(r0), 0.0012);
    let m_d2 = SvCheyetteModel::new_constant(
        Dual2::<2>::from_value(kap0),
        Dual2::<2>::variable(sig0, 0),
        Dual2::<2>::from_value(skew0),
        Dual2::<2>::from_value(1.2),
        Dual2::<2>::variable(eps0, 1),
        Dual2::<2>::from_value(rho0),
        5.0,
    );
    let jet2 = price_sv_cheyette_european_swaption(
        &m_d2,
        &c_d2,
        &SvCheyetteEuropeanSwaptionSpec {
            notional: Dual2::from_value(notional),
            expiry,
            swap_times: swap_times.clone(),
            strike: Dual2::from_value(s0 + 0.005),
            is_payer: true,
        },
    )
    .unwrap()
    .price;
    let h_s = 2e-5;
    let h_e = 1e-4;
    let d2_ss = central_fd_hess_diag(|x| eval_f64(x, skew0, eps0, rho0, kap0, r0), sig0, h_s);
    let d2_ee = central_fd_hess_diag(|x| eval_f64(sig0, skew0, x, rho0, kap0, r0), eps0, h_e);
    let d2_se = (eval_f64(sig0 + h_s, skew0, eps0 + h_e, rho0, kap0, r0)
        - eval_f64(sig0 + h_s, skew0, eps0 - h_e, rho0, kap0, r0)
        - eval_f64(sig0 - h_s, skew0, eps0 + h_e, rho0, kap0, r0)
        + eval_f64(sig0 - h_s, skew0, eps0 - h_e, rho0, kap0, r0))
        / (4.0 * h_s * h_e);
    assert!((jet2.d2[0][0] - d2_ss).abs() / d2_ss.abs().max(1.0) < 1e-5);
    assert!((jet2.d2[1][1] - d2_ee).abs() / d2_ee.abs().max(1.0) < 1e-5);
    assert!((jet2.d2[0][1] - d2_se).abs() / d2_se.abs().max(1.0) < 1e-5);

    // Reverse-mode TapeVar AAD parity.
    let guard = TapeScope::guard();
    let tv_sig = TapeScope::with_active(|t| t.input(sig0));
    let tv_skew = TapeScope::with_active(|t| t.input(skew0));
    let tv_eps = TapeScope::with_active(|t| t.input(eps0));
    let tv_rho = TapeScope::with_active(|t| t.input(rho0));
    let tv_kap = TapeScope::with_active(|t| t.input(kap0));
    let tv_r0 = TapeScope::with_active(|t| t.input(r0));
    let c_tv = LinearZeroCurve::upward(tv_r0, 0.0012);
    let m_tv = SvCheyetteModel::new_constant(
        tv_kap,
        tv_sig,
        tv_skew,
        TapeVar::from_f64(1.2),
        tv_eps,
        tv_rho,
        5.0,
    );
    let p_tv = price_sv_cheyette_european_swaption(
        &m_tv,
        &c_tv,
        &SvCheyetteEuropeanSwaptionSpec {
            notional: TapeVar::from_f64(notional),
            expiry,
            swap_times,
            strike: TapeVar::from_f64(s0 + 0.005),
            is_payer: true,
        },
    )
    .unwrap()
    .price;
    let adj = TapeScope::gradient_from(p_tv);
    let tv_grads = [
        adj.gradient(tv_sig),
        adj.gradient(tv_skew),
        adj.gradient(tv_eps),
        adj.gradient(tv_rho),
        adj.gradient(tv_kap),
        adj.gradient(tv_r0),
    ];
    for i in 0..6 {
        let rel = (tv_grads[i] - jet1.d[i]).abs() / jet1.d[i].abs().max(1.0);
        assert!(
            rel < 1e-11,
            "TapeVar gradient mismatch idx={i}: {} vs {}",
            tv_grads[i],
            jet1.d[i]
        );
    }
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn sv_cheyette_smile_calibration_and_1_2_pass_ift_sensitivities() {
    let curve = LinearZeroCurve::upward(0.032, 0.0010);
    let notional = 1.0;

    // 1. Multi-expiry co-terminal smile calibration (1Yx4Y + 2Yx3Y = 2 pillars -> 6 params, 10 quotes).
    let true_multi = SvCheyetteModel::new(
        0.04,
        1.1,
        0.55,
        -0.35,
        vec![
            SvCheyettePillar {
                time: 1.0,
                sigma: 0.0082,
                skew_b: 12.0,
            },
            SvCheyettePillar {
                time: 2.0,
                sigma: 0.0094,
                skew_b: 17.0,
            },
        ],
    );
    let swap_1y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let swap_2y = vec![2.0, 3.0, 4.0, 5.0];
    let p1 = project_sv_cheyette_swaption(&true_multi, &curve, 1.0, &swap_1y).unwrap();
    let p2 = project_sv_cheyette_swaption(&true_multi, &curve, 2.0, &swap_2y).unwrap();

    let offsets = [-0.012, -0.006, 0.0, 0.006, 0.012];
    let mut multi_quotes = Vec::new();
    for (expiry, swap_times, s0) in [
        (1.0, swap_1y.clone(), p1.forward_swap_rate),
        (2.0, swap_2y.clone(), p2.forward_swap_rate),
    ] {
        let ks: Vec<f64> = offsets.iter().map(|&d| s0 + d).collect();
        let (_, mkt_ps) = price_sv_cheyette_european_swaption_strip(
            &true_multi,
            &curve,
            notional,
            expiry,
            &swap_times,
            &ks,
            true,
        )
        .unwrap();
        for (&k, &mp) in ks.iter().zip(&mkt_ps) {
            multi_quotes.push(SvCheyetteSmileQuote {
                notional,
                expiry,
                swap_times: swap_times.clone(),
                strike: k,
                market_price: mp,
                weight: 100.0,
                is_payer: true,
            });
        }
    }

    let mut cfg_multi = SvCheyetteCalibrationConfig::new(0.04, 1.1, vec![1.0, 2.0]);
    cfg_multi.initial_sigmas = vec![0.0070, 0.0080];
    cfg_multi.initial_skews = vec![5.0, 5.0];
    cfg_multi.initial_epsilon_v = 0.40;
    cfg_multi.initial_rho_xv = -0.15;
    cfg_multi.mode = SvCheyetteCalibrationMode::SequentialThenJoint;
    cfg_multi.tol = 1e-12;

    let fit_multi =
        calibrate_sv_cheyette_swaption_smile(&curve, &multi_quotes, &cfg_multi).unwrap();
    assert!(
        fit_multi.rmse < 1e-6 && fit_multi.max_abs_error < 1e-6,
        "multi-expiry calibration error too large: rmse={}, max={}",
        fit_multi.rmse,
        fit_multi.max_abs_error
    );
    assert!((fit_multi.model.pillars[0].sigma - 0.0082).abs() < 1e-5);
    assert!((fit_multi.model.pillars[1].sigma - 0.0094).abs() < 1e-5);
    assert!((fit_multi.model.pillars[0].skew_b - 12.0).abs() < 1e-2);
    assert!((fit_multi.model.pillars[1].skew_b - 17.0).abs() < 1e-2);
    assert!((fit_multi.model.epsilon_v - 0.55).abs() < 1e-3);
    assert!((fit_multi.model.rho_xv - (-0.35)).abs() < 1e-3);

    // 2. Single-expiry 5-strike overdetermined ATM+skew+butterfly strip -> exact 1-/2-pass IFT
    //    verification for Dual, Dual2 (full Hessian!), TapeVar, and IftSystemSensitivity vs FD!
    let true_1p = SvCheyetteModel::new_constant(0.04, 0.0088, 14.0, 1.15, 0.58, -0.38, 2.0);
    let pr1 = project_sv_cheyette_swaption(&true_1p, &curve, 2.0, &swap_2y).unwrap();
    let ks5: Vec<f64> = [-0.014, -0.007, 0.0, 0.007, 0.014]
        .iter()
        .map(|&d| pr1.forward_swap_rate + d)
        .collect();
    let (_, mkt5) = price_sv_cheyette_european_swaption_strip(
        &true_1p, &curve, notional, 2.0, &swap_2y, &ks5, true,
    )
    .unwrap();

    let run_calib_f64 = |dq0: f64, dq2: f64| -> [f64; 4] {
        let mut qs: Vec<SvCheyetteSmileQuote<f64>> = ks5
            .iter()
            .zip(&mkt5)
            .enumerate()
            .map(|(i, (&k, &mp))| SvCheyetteSmileQuote {
                notional,
                expiry: 2.0,
                swap_times: swap_2y.clone(),
                strike: k,
                market_price: mp
                    + if i == 0 {
                        dq0
                    } else if i == 2 {
                        dq2
                    } else {
                        0.0
                    },
                weight: 100.0,
                is_payer: true,
            })
            .collect();
        let mut cfg = SvCheyetteCalibrationConfig::new(0.04, 1.15, vec![2.0]);
        cfg.initial_sigmas = vec![0.0080];
        cfg.initial_skews = vec![10.0];
        cfg.initial_epsilon_v = 0.50;
        cfg.initial_rho_xv = -0.30;
        cfg.mode = SvCheyetteCalibrationMode::Joint;
        cfg.tol = 1e-13;
        let res = calibrate_sv_cheyette_swaption_smile(&curve, &qs, &cfg).unwrap();
        qs.clear();
        [
            res.model.pillars[0].sigma,
            res.model.pillars[0].skew_b,
            res.model.epsilon_v,
            res.model.rho_xv,
        ]
    };

    // Dual (1-pass IFT) & Dual2 (2-pass IFT) wrt quote 0 (wing) and quote 2 (ATM).
    let curve_d2 = LinearZeroCurve::upward(Dual2::<2>::from_value(0.032), 0.0010);
    let quotes_d2: Vec<SvCheyetteSmileQuote<Dual2<2>>> = ks5
        .iter()
        .zip(&mkt5)
        .enumerate()
        .map(|(i, (&k, &mp))| SvCheyetteSmileQuote {
            notional: Dual2::from_value(notional),
            expiry: 2.0,
            swap_times: swap_2y.clone(),
            strike: Dual2::from_value(k),
            market_price: if i == 0 {
                Dual2::<2>::variable(mp, 0)
            } else if i == 2 {
                Dual2::<2>::variable(mp, 1)
            } else {
                Dual2::from_value(mp)
            },
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_d2 = SvCheyetteCalibrationConfig::new(
        Dual2::<2>::from_value(0.04),
        Dual2::<2>::from_value(1.15),
        vec![2.0],
    );
    cfg_d2.initial_sigmas = vec![0.0080];
    cfg_d2.initial_skews = vec![10.0];
    cfg_d2.initial_epsilon_v = 0.50;
    cfg_d2.initial_rho_xv = -0.30;
    cfg_d2.mode = SvCheyetteCalibrationMode::Joint;
    cfg_d2.tol = 1e-13;
    let fit_d2 = calibrate_sv_cheyette_swaption_smile(&curve_d2, &quotes_d2, &cfg_d2).unwrap();
    assert!(fit_d2.rmse < 1e-11);

    let params_d2 = [
        fit_d2.model.pillars[0].sigma,
        fit_d2.model.pillars[0].skew_b,
        fit_d2.model.epsilon_v,
        fit_d2.model.rho_xv,
    ];

    // Check IftSystemSensitivity JVP matches Dual2 first derivatives.
    let jvp0 = fit_d2.sensitivity.jvp(&[1.0, 0.0, 0.0, 0.0, 0.0]);
    let jvp2 = fit_d2.sensitivity.jvp(&[0.0, 0.0, 1.0, 0.0, 0.0]);

    let h1 = 2e-7;
    let p_p1_0 = run_calib_f64(h1, 0.0);
    let p_m1_0 = run_calib_f64(-h1, 0.0);
    let p_p2_0 = run_calib_f64(2.0 * h1, 0.0);
    let p_m2_0 = run_calib_f64(-2.0 * h1, 0.0);
    let p_0_p1 = run_calib_f64(0.0, h1);
    let p_0_m1 = run_calib_f64(0.0, -h1);
    let p_0_p2 = run_calib_f64(0.0, 2.0 * h1);
    let p_0_m2 = run_calib_f64(0.0, -2.0 * h1);

    let h = 2e-7;
    let p_00 = run_calib_f64(0.0, 0.0);
    let p_pp = run_calib_f64(h, h);
    let p_pm = run_calib_f64(h, -h);
    let p_mp = run_calib_f64(-h, h);
    let p_mm = run_calib_f64(-h, -h);

    for k in 0..4 {
        let fd_d0 = (-p_p2_0[k] + 8.0 * p_p1_0[k] - 8.0 * p_m1_0[k] + p_m2_0[k]) / (12.0 * h1);
        let fd_d1 = (-p_0_p2[k] + 8.0 * p_0_p1[k] - 8.0 * p_0_m1[k] + p_0_m2[k]) / (12.0 * h1);
        let fd_h00 = (p_p1_0[k] - 2.0 * p_00[k] + p_m1_0[k]) / (h * h);
        let fd_h11 = (p_0_p1[k] - 2.0 * p_00[k] + p_0_m1[k]) / (h * h);
        let fd_h01 = (p_pp[k] - p_pm[k] - p_mp[k] + p_mm[k]) / (4.0 * h * h);

        assert!(
            (params_d2[k].d1[0] - fd_d0).abs() / fd_d0.abs().max(1.0) < 1e-7,
            "IFT d1[0] mismatch param {k}: {} vs fd={fd_d0}",
            params_d2[k].d1[0]
        );
        assert!(
            (params_d2[k].d1[1] - fd_d1).abs() / fd_d1.abs().max(1.0) < 1e-7,
            "IFT d1[1] mismatch param {k}: {} vs fd={fd_d1}",
            params_d2[k].d1[1]
        );
        assert!((jvp0[k] - params_d2[k].d1[0]).abs() / jvp0[k].abs().max(1.0) < 1e-10);
        assert!((jvp2[k] - params_d2[k].d1[1]).abs() / jvp2[k].abs().max(1.0) < 1e-10);

        // 2-pass IFT Hessian parity!
        assert!(
            (params_d2[k].d2[0][0] - fd_h00).abs() / fd_h00.abs().max(10.0) < 5e-3,
            "IFT d2[0][0] mismatch param {k}: {} vs fd={fd_h00}",
            params_d2[k].d2[0][0]
        );
        assert!(
            (params_d2[k].d2[1][1] - fd_h11).abs() / fd_h11.abs().max(10.0) < 5e-3,
            "IFT d2[1][1] mismatch param {k}: {} vs fd={fd_h11}",
            params_d2[k].d2[1][1]
        );
        assert!(
            (params_d2[k].d2[0][1] - fd_h01).abs() / fd_h01.abs().max(10.0) < 5e-3,
            "IFT d2[0][1] mismatch param {k}: {} vs fd={fd_h01}",
            params_d2[k].d2[0][1]
        );
    }

    // Reverse-mode TapeVar IFT AAD parity vs IftSystemSensitivity VJP!
    let guard = TapeScope::guard();
    let tv_mkt: Vec<TapeVar> = mkt5
        .iter()
        .map(|&mp| TapeScope::with_active(|t| t.input(mp)))
        .collect();
    let curve_tv = LinearZeroCurve::upward(TapeVar::from_f64(0.032), 0.0010);
    let quotes_tv: Vec<SvCheyetteSmileQuote<TapeVar>> = ks5
        .iter()
        .zip(&tv_mkt)
        .map(|(&k, &mp)| SvCheyetteSmileQuote {
            notional: TapeVar::from_f64(notional),
            expiry: 2.0,
            swap_times: swap_2y.clone(),
            strike: TapeVar::from_f64(k),
            market_price: mp,
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_tv = SvCheyetteCalibrationConfig::new(
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.15),
        vec![2.0],
    );
    cfg_tv.initial_sigmas = vec![0.0080];
    cfg_tv.initial_skews = vec![10.0];
    cfg_tv.initial_epsilon_v = 0.50;
    cfg_tv.initial_rho_xv = -0.30;
    cfg_tv.mode = SvCheyetteCalibrationMode::Joint;
    cfg_tv.tol = 1e-13;
    let fit_tv = calibrate_sv_cheyette_swaption_smile(&curve_tv, &quotes_tv, &cfg_tv).unwrap();

    // Linear objective combining all 4 calibrated parameters -> check TapeVar adjoint vs VJP.
    let w_obj = [100.0, 0.1, 1.0, 2.0];
    let obj_tv = fit_tv.model.pillars[0].sigma * w_obj[0]
        + fit_tv.model.pillars[0].skew_b * w_obj[1]
        + fit_tv.model.epsilon_v * w_obj[2]
        + fit_tv.model.rho_xv * w_obj[3];
    let adj = TapeScope::gradient_from(obj_tv);
    let vjp_ref = fit_tv.sensitivity.vjp(&w_obj);
    for i in 0..5 {
        let tv_g = adj.gradient(tv_mkt[i]);
        let rel = (tv_g - vjp_ref[i]).abs() / vjp_ref[i].abs().max(1.0);
        assert!(
            rel < 1e-10,
            "TapeVar IFT VJP mismatch quote {i}: {tv_g} vs {}",
            vjp_ref[i]
        );
    }
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn sv_cheyette_bermudan_2d_adi_matches_qe_lsmc_dominates_europeans_and_ad() {
    let curve = LinearZeroCurve::upward(0.030, 0.0015);
    let notional = 1_000_000.0;
    let swap_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let exercise_times = vec![1.0, 2.0, 3.0, 4.0];

    let model = SvCheyetteModel::new_constant(0.04, 0.0090, 12.0, 1.25, 0.55, -0.40, 5.0);
    let atm_rate = project_sv_cheyette_swaption(&model, &curve, 1.0, &swap_times)
        .unwrap()
        .forward_swap_rate;

    let adi_cfg = SvCheyetteAdiConfig {
        n_x: 55,
        n_v: 25,
        time_steps_per_year: 24,
        min_time_steps: 24,
        ..Default::default()
    };
    let mc_cfg = SvCheyetteQeMcConfig {
        n_paths: 32_768,
        steps_per_year: 24,
        min_steps: 24,
        seed: 777123,
        psi_critical: 1.5,
    };

    for &is_payer in &[true, false] {
        let berm_spec = SvCheyetteBermudanSpec {
            notional,
            exercise_times: exercise_times.clone(),
            swap_times: swap_times.clone(),
            strike: atm_rate,
            is_payer,
        };
        let adi_berm =
            price_sv_cheyette_bermudan_adi(&model, &curve, &berm_spec, &adi_cfg).unwrap();
        let mc_berm = price_sv_cheyette_qe_mc(&model, &curve, &berm_spec, &mc_cfg).unwrap();

        // 1. Bermudan price matches 2-fold cross-fitted Andersen-QE LSMC within < 1%!
        let rel_diff = (adi_berm.price - mc_berm.bermudan_price).abs() / adi_berm.price;
        assert!(
            rel_diff < 0.01,
            "Bermudan 2D HV-ADI vs QE-LSMC mismatch (payer={is_payer}): adi={:.2} vs mc={:.2} (se={:.2}, rel={:.4})",
            adi_berm.price,
            mc_berm.bermudan_price,
            mc_berm.bermudan_std_error,
            rel_diff
        );

        // 2. Bermudan strictly dominates EVERY constituent European swaption (both ADI & Riccati & MC).
        let mut max_euro_adi = 0.0_f64;
        let mut max_euro_ric = 0.0_f64;
        for (idx, &te) in exercise_times.iter().enumerate() {
            let tail = swap_times[idx..].to_vec();
            let euro_adi = price_sv_cheyette_bermudan_adi(
                &model,
                &curve,
                &SvCheyetteBermudanSpec {
                    notional,
                    exercise_times: vec![te],
                    swap_times: tail.clone(),
                    strike: atm_rate,
                    is_payer,
                },
                &adi_cfg,
            )
            .unwrap()
            .price;
            let euro_ric = price_sv_cheyette_european_swaption(
                &model,
                &curve,
                &SvCheyetteEuropeanSwaptionSpec {
                    notional,
                    expiry: te,
                    swap_times: tail,
                    strike: atm_rate,
                    is_payer,
                },
            )
            .unwrap()
            .price;
            max_euro_adi = max_euro_adi.max(euro_adi);
            max_euro_ric = max_euro_ric.max(euro_ric);
            assert!(
                adi_berm.price > euro_adi,
                "Bermudan must dominate European at T_e={te}: berm={} <= euro={}",
                adi_berm.price,
                euro_adi
            );
            assert!(
                mc_berm.bermudan_price
                    >= mc_berm.european_prices[idx] - 3.0 * mc_berm.bermudan_std_error,
                "MC Bermudan must dominate MC European at T_e={te}"
            );
        }
        // Positive switch-option value (> 2% over best European on 4-exercise 5Y Bermudan).
        assert!(adi_berm.price > max_euro_adi * 1.02);
        assert!(adi_berm.price > max_euro_ric * 1.01);
    }

    // 3. Generic <T: Real> Dual & TapeVar AD parity through 2D HV-ADI Bermudan tridiagonal sweeps!
    let small_adi = SvCheyetteAdiConfig {
        n_x: 31,
        n_v: 15,
        time_steps_per_year: 12,
        min_time_steps: 12,
        ..Default::default()
    };
    let eval_berm = |sig: f64, eps: f64, k: f64| -> f64 {
        let m = SvCheyetteModel::new_constant(0.04, sig, 12.0, 1.25, eps, -0.40, 5.0);
        price_sv_cheyette_bermudan_adi(
            &m,
            &curve,
            &SvCheyetteBermudanSpec {
                notional,
                exercise_times: exercise_times.clone(),
                swap_times: swap_times.clone(),
                strike: k,
                is_payer: true,
            },
            &small_adi,
        )
        .unwrap()
        .price
    };
    let c_d = LinearZeroCurve::upward(Dual::<3>::from_value(0.030), 0.0015);
    let m_d = SvCheyetteModel::new_constant(
        Dual::<3>::from_value(0.04),
        Dual::<3>::variable(0.0090, 0),
        Dual::<3>::from_value(12.0),
        Dual::<3>::from_value(1.25),
        Dual::<3>::variable(0.55, 1),
        Dual::<3>::from_value(-0.40),
        5.0,
    );
    let p_d = price_sv_cheyette_bermudan_adi(
        &m_d,
        &c_d,
        &SvCheyetteBermudanSpec {
            notional: Dual::from_value(notional),
            exercise_times: exercise_times.clone(),
            swap_times: swap_times.clone(),
            strike: Dual::<3>::variable(atm_rate, 2),
            is_payer: true,
        },
        &small_adi,
    )
    .unwrap()
    .price;

    // Compare against centered FD with the same detached grid! (Small h stays well inside the smooth interior.)
    let fd_sig = central_fd4(|s| eval_berm(s, 0.55, atm_rate), 0.0090, 1e-6);
    let fd_eps = central_fd4(|e| eval_berm(0.0090, e, atm_rate), 0.55, 1e-5);
    let fd_k = central_fd4(|k| eval_berm(0.0090, 0.55, k), atm_rate, 1e-6);
    assert!((p_d.d[0] - fd_sig).abs() / fd_sig.abs().max(1.0) < 5e-3);
    assert!((p_d.d[1] - fd_eps).abs() / fd_eps.abs().max(1.0) < 1e-2);
    assert!((p_d.d[2] - fd_k).abs() / fd_k.abs().max(1.0) < 1e-5);

    let guard = TapeScope::guard();
    let tv_sig = TapeScope::with_active(|t| t.input(0.0090));
    let tv_eps = TapeScope::with_active(|t| t.input(0.55));
    let tv_k = TapeScope::with_active(|t| t.input(atm_rate));
    let c_tv = LinearZeroCurve::upward(TapeVar::from_f64(0.030), 0.0015);
    let m_tv = SvCheyetteModel::new_constant(
        TapeVar::from_f64(0.04),
        tv_sig,
        TapeVar::from_f64(12.0),
        TapeVar::from_f64(1.25),
        tv_eps,
        TapeVar::from_f64(-0.40),
        5.0,
    );
    let p_tv = price_sv_cheyette_bermudan_adi(
        &m_tv,
        &c_tv,
        &SvCheyetteBermudanSpec {
            notional: TapeVar::from_f64(notional),
            exercise_times,
            swap_times,
            strike: tv_k,
            is_payer: true,
        },
        &small_adi,
    )
    .unwrap()
    .price;
    let adj = TapeScope::gradient_from(p_tv);
    assert!((adj.gradient(tv_sig) - p_d.d[0]).abs() / p_d.d[0].abs().max(1.0) < 1e-10);
    assert!((adj.gradient(tv_eps) - p_d.d[1]).abs() / p_d.d[1].abs().max(1.0) < 1e-10);
    assert!((adj.gradient(tv_k) - p_d.d[2]).abs() / p_d.d[2].abs().max(1.0) < 1e-10);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn sv_cheyette_cms_convexity_and_cms_spread_options_match_qe_mc_and_parity() {
    let curve = LinearZeroCurve::upward(0.025, 0.0020);
    let notional = 1_000_000.0;
    let tf = 3.0;
    let tp = 3.25;
    let swap_10y: Vec<f64> = (0..=10).map(|i| tf + i as f64).collect();
    let swap_2y: Vec<f64> = (0..=2).map(|i| tf + i as f64).collect();

    let model = SvCheyetteModel::new_constant(0.06, 0.0095, 14.0, 1.15, 0.60, -0.45, 5.0);
    let adi_cfg = SvCheyetteAdiConfig {
        n_x: 61,
        n_v: 25,
        time_steps_per_year: 24,
        min_time_steps: 24,
        ..Default::default()
    };
    let mc_cfg = SvCheyetteQeMcConfig {
        n_paths: 32_768,
        steps_per_year: 24,
        min_steps: 24,
        seed: 991122,
        psi_critical: 1.5,
    };

    // 1. Single-rate 3Yx10Y CMS coupon & caplet/floorlet.
    let s10_0 = model
        .swap_rate_and_annuity(&curve, 0.0, &swap_10y, 0.0, 0.0)
        .unwrap()
        .0;
    let cms_spec = SvCheyetteCmsSpec::single_rate(
        notional,
        tf,
        tp,
        1.0,
        swap_10y.clone(),
        s10_0 + 0.002,
        true,
    );
    let cms_adi = price_sv_cheyette_cms_and_spread(&model, &curve, &cms_spec, &adi_cfg).unwrap();
    let cms_mc = price_sv_cheyette_cms_qe_mc(&model, &curve, &cms_spec, &mc_cfg).unwrap();

    // Positive CMS convexity adjustment for payment at T_p ~ T_f << swap duration.
    assert!(
        cms_adi.convexity_adjustment_1 > 5e-4,
        "expected substantial positive CMS convexity adjustment, got {}",
        cms_adi.convexity_adjustment_1
    );
    // Exact CMS put-call parity (< 1e-12 relative).
    let parity_cms = (cms_adi.caplet_pv - cms_adi.floorlet_pv)
        - notional
            * cms_spec.accrual_factor
            * cms_adi.discount_factor_pay
            * (cms_adi.cms_expected_rate_1 - cms_spec.strike);
    assert!(
        parity_cms.abs() < 1e-9,
        "CMS put-call parity error: {parity_cms}"
    );
    // Match 3-state Andersen-QE MC on CMS convexity adjustment and caplet PV.
    assert!(
        (cms_adi.cms_expected_rate_1 - cms_mc.cms_expected_rate_1).abs() < 2.5e-4,
        "CMS expected rate ADI={} vs MC={}",
        cms_adi.cms_expected_rate_1,
        cms_mc.cms_expected_rate_1
    );
    let opt_tol = (4.0 * cms_mc.option_std_error).max(0.015 * cms_adi.option_pv);
    assert!(
        (cms_adi.option_pv - cms_mc.option_pv).abs() < opt_tol,
        "CMS caplet ADI={:.2} vs MC={:.2} (se={:.2})",
        cms_adi.option_pv,
        cms_mc.option_pv,
        cms_mc.option_std_error
    );

    // 2. Live forward-smile 10Y - 2Y CMS-spread option.
    let s2_0 = model
        .swap_rate_and_annuity(&curve, 0.0, &swap_2y, 0.0, 0.0)
        .unwrap()
        .0;
    let spread_strike = s10_0 - s2_0;
    let spread_spec = SvCheyetteCmsSpec {
        notional,
        fixing_time: tf,
        payment_time: tp,
        accrual_factor: 1.0,
        swap_times_1: swap_10y.clone(),
        swap_times_2: Some(swap_2y.clone()),
        gearing_1: 1.0,
        gearing_2: 1.0,
        margin: 0.0,
        strike: spread_strike,
        is_cap: true,
    };
    let sp_adi = price_sv_cheyette_cms_and_spread(&model, &curve, &spread_spec, &adi_cfg).unwrap();
    let sp_mc = price_sv_cheyette_cms_qe_mc(&model, &curve, &spread_spec, &mc_cfg).unwrap();

    assert!(sp_adi.option_pv > 100.0);
    assert!(sp_adi.convexity_adjustment_1 > sp_adi.convexity_adjustment_2.unwrap());
    let expected_spread = sp_adi.cms_expected_rate_1 - sp_adi.cms_expected_rate_2.unwrap();
    let parity_sp = (sp_adi.caplet_pv - sp_adi.floorlet_pv)
        - notional
            * spread_spec.accrual_factor
            * sp_adi.discount_factor_pay
            * (expected_spread - spread_strike);
    assert!(
        parity_sp.abs() < 1e-9,
        "CMS spread put-call parity error: {parity_sp}"
    );
    let sp_tol = (4.5 * sp_mc.option_std_error).max(0.025 * sp_adi.option_pv);
    assert!(
        (sp_adi.option_pv - sp_mc.option_pv).abs() < sp_tol,
        "CMS spread option ADI={:.2} vs MC={:.2} (se={:.2})",
        sp_adi.option_pv,
        sp_mc.option_pv,
        sp_mc.option_std_error
    );

    // Dual AD strike delta check on CMS-spread caplet.
    let c_d = LinearZeroCurve::upward(Dual::<1>::from_value(0.025), 0.0020);
    let m_d = SvCheyetteModel::new_constant(
        Dual::<1>::from_value(0.06),
        Dual::<1>::from_value(0.0095),
        Dual::<1>::from_value(14.0),
        Dual::<1>::from_value(1.15),
        Dual::<1>::from_value(0.60),
        Dual::<1>::from_value(-0.45),
        5.0,
    );
    let sp_d = price_sv_cheyette_cms_and_spread(
        &m_d,
        &c_d,
        &SvCheyetteCmsSpec {
            notional: Dual::from_value(notional),
            fixing_time: tf,
            payment_time: tp,
            accrual_factor: 1.0,
            swap_times_1: swap_10y,
            swap_times_2: Some(swap_2y),
            gearing_1: Dual::one(),
            gearing_2: Dual::one(),
            margin: Dual::zero(),
            strike: Dual::<1>::variable(spread_strike, 0),
            is_cap: true,
        },
        &SvCheyetteAdiConfig {
            n_x: 35,
            n_v: 15,
            time_steps_per_year: 12,
            min_time_steps: 12,
            ..Default::default()
        },
    )
    .unwrap();
    let small_cfg = SvCheyetteAdiConfig {
        n_x: 35,
        n_v: 15,
        time_steps_per_year: 12,
        min_time_steps: 12,
        ..Default::default()
    };
    let fd_k = central_fd4(
        |k| {
            let mut s = spread_spec.clone();
            s.strike = k;
            price_sv_cheyette_cms_and_spread(&model, &curve, &s, &small_cfg)
                .unwrap()
                .option_pv
        },
        spread_strike,
        1e-6,
    );
    assert!((sp_d.option_pv.d[0] - fd_k).abs() / fd_k.abs().max(1.0) < 1e-4);
}

#[test]
fn sv_cheyette_input_validation_and_tape_rollback_zero_leaked_ops() {
    let guard = TapeScope::guard();
    let tv_r = TapeScope::with_active(|t| t.input(0.03));
    let tv_sig = TapeScope::with_active(|t| t.input(0.008));
    let tv_k = TapeScope::with_active(|t| t.input(0.03));
    let curve_tv = LinearZeroCurve::flat(tv_r);
    let good_model = SvCheyetteModel::new_constant(
        TapeVar::from_f64(0.04),
        tv_sig,
        TapeVar::from_f64(10.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.5),
        TapeVar::from_f64(-0.3),
        5.0,
    );

    let check_rollback = |res: Result<(), RatesError>, label: &str| {
        assert!(
            matches!(res, Err(RatesError::InvalidInput(_))),
            "{label} should return InvalidInput"
        );
    };

    // 1. Invalid model parameters (kappa < 0, theta_v <= 0, eps_v < 0, |rho| >= 1, v0 <= 0, empty pillars).
    let bad_models = [
        SvCheyetteModel::new_constant(
            TapeVar::from_f64(-0.01),
            tv_sig,
            TapeVar::zero(),
            TapeVar::one(),
            TapeVar::from_f64(0.4),
            TapeVar::zero(),
            5.0,
        ),
        SvCheyetteModel::new_constant(
            TapeVar::from_f64(0.03),
            tv_sig,
            TapeVar::zero(),
            TapeVar::zero(),
            TapeVar::from_f64(0.4),
            TapeVar::zero(),
            5.0,
        ),
        SvCheyetteModel::new_constant(
            TapeVar::from_f64(0.03),
            tv_sig,
            TapeVar::zero(),
            TapeVar::one(),
            TapeVar::from_f64(-0.1),
            TapeVar::zero(),
            5.0,
        ),
        SvCheyetteModel::new_constant(
            TapeVar::from_f64(0.03),
            tv_sig,
            TapeVar::zero(),
            TapeVar::one(),
            TapeVar::from_f64(0.4),
            TapeVar::from_f64(1.0),
            5.0,
        ),
        SvCheyetteModel::new(
            TapeVar::from_f64(0.03),
            TapeVar::one(),
            TapeVar::from_f64(0.4),
            TapeVar::zero(),
            vec![],
        ),
    ];

    for (idx, bm) in bad_models.iter().enumerate() {
        let before = TapeScope::with_active(|t| t.len());
        let res = price_sv_cheyette_european_swaption(
            bm,
            &curve_tv,
            &SvCheyetteEuropeanSwaptionSpec {
                notional: TapeVar::from_f64(1e6),
                expiry: 1.0,
                swap_times: vec![1.0, 2.0, 3.0],
                strike: tv_k,
                is_payer: true,
            },
        )
        .map(|_| ());
        check_rollback(res, &format!("bad_model_{idx}"));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }

    // 2. Invalid swaption schedule, Bermudan spec, CMS spec, and underdetermined calibration.
    let before = TapeScope::with_active(|t| t.len());
    check_rollback(
        price_sv_cheyette_european_swaption(
            &good_model,
            &curve_tv,
            &SvCheyetteEuropeanSwaptionSpec {
                notional: TapeVar::from_f64(1e6),
                expiry: 2.0,
                swap_times: vec![1.0, 2.0, 3.0], // starts before expiry!
                strike: tv_k,
                is_payer: true,
            },
        )
        .map(|_| ()),
        "swap_before_expiry",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    check_rollback(
        price_sv_cheyette_bermudan_adi(
            &good_model,
            &curve_tv,
            &SvCheyetteBermudanSpec {
                notional: TapeVar::from_f64(1e6),
                exercise_times: vec![2.0, 1.0], // unsorted!
                swap_times: vec![1.0, 2.0, 3.0],
                strike: tv_k,
                is_payer: true,
            },
            &SvCheyetteAdiConfig::default(),
        )
        .map(|_| ()),
        "unsorted_bermudan",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    check_rollback(
        price_sv_cheyette_cms_and_spread(
            &good_model,
            &curve_tv,
            &SvCheyetteCmsSpec::single_rate(
                TapeVar::from_f64(1e6),
                2.0,
                1.5, // payment before fixing!
                1.0,
                vec![2.0, 3.0, 4.0],
                tv_k,
                true,
            ),
            &SvCheyetteAdiConfig::default(),
        )
        .map(|_| ()),
        "cms_pay_before_fix",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let cfg_under = SvCheyetteCalibrationConfig::new(
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.0),
        vec![1.0],
    );
    check_rollback(
        calibrate_sv_cheyette_swaption_smile(
            &curve_tv,
            &[SvCheyetteSmileQuote {
                notional: TapeVar::one(),
                expiry: 1.0,
                swap_times: vec![1.0, 2.0, 3.0],
                strike: tv_k,
                market_price: TapeVar::from_f64(0.01),
                weight: 1.0,
                is_payer: true,
            }],
            &cfg_under,
        )
        .map(|_| ()),
        "underdetermined_calib",
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn tenor_swaption_transport_irregular_holiday_payment_lags_split_lags_and_ad() {
    let origin = Date::from_ymd(2024, 6, 14).unwrap();
    let cal_target = Arc::new(BitsetCalendar::target());
    let cal_us = Arc::new(BitsetCalendar::us_settlement());
    let act360 = DayCounter::Act360;
    let act365 = DayCounter::Act365Fixed;
    let bond_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);

    let ib3 = Arc::new(
        RateIndex::ibor(
            "EUR-3M",
            Period::Months(3),
            cal_target.clone(),
            2,
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let ib6 = Arc::new(
        RateIndex::ibor(
            "EUR-6M",
            Period::Months(6),
            cal_target.clone(),
            2,
            BusinessDayConvention::ModifiedFollowing,
            true,
            DayCounter::Act360,
        )
        .unwrap(),
    );
    let h3 = IndexFixings::empty(&ib3);
    let h6 = IndexFixings::empty(&ib6);

    let disc = LinearZeroCurve {
        ref_date: origin,
        r0: 0.026,
        slope: 0.0005,
    };
    let fwd3 = LinearZeroCurve {
        ref_date: origin,
        r0: 0.030,
        slope: 0.0007,
    };
    let fwd6 = LinearZeroCurve {
        ref_date: origin,
        r0: 0.034,
        slope: 0.0006,
    };
    let m3 = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: Default::default(),
        forward: &fwd3,
        curve_clock: &act365,
    };
    let m6 = IndexMarket {
        as_of: origin,
        history: &h6,
        policy: Default::default(),
        forward: &fwd6,
        curve_clock: &act365,
    };

    // 1. Per-coupon irregular holiday payment lags via `TenorIborLegCashFlows::resolve_actual_payments`.
    let start = Date::from_ymd(2025, 6, 16).unwrap();
    let end = Date::from_ymd(2027, 6, 16).unwrap();
    let sched6 = ScheduleBuilder::new(start, end, Period::Months(6), cal_target.clone())
        .convention(BusinessDayConvention::ModifiedFollowing)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .end_of_month(false)
        .try_build()
        .unwrap();
    let irregular_lags = [0_i32, 3, 1, 4]; // distinct per-coupon holiday lags!
    let irregular_coupons: Vec<IborCoupon> = sched6
        .dates()
        .windows(2)
        .enumerate()
        .map(|(i, w)| {
            let pay_d = cal_target
                .try_advance(
                    w[1],
                    Period::Days(irregular_lags[i]),
                    BusinessDayConvention::Following,
                    false,
                )
                .unwrap();
            IborCoupon::resolve(
                ib6.clone(),
                w[0],
                w[1],
                pay_d,
                act360.clone(),
                None,
                IborCouponConvention::default(),
            )
            .unwrap()
        })
        .collect();
    let notionals = vec![1_000_000.0; irregular_coupons.len()];
    let expected_leg_pv: f64 = irregular_coupons
        .iter()
        .map(|c| {
            let fwd = c.value(&m6, 1.0, 1.0, 0.0).unwrap().rate;
            let t_pay = act360.year_fraction(origin, c.payment_date(), None, None);
            1_000_000.0 * c.accrual_fraction() * fwd * disc.discount_factor(t_pay)
        })
        .sum();

    for mode in [
        TenorBasisSpreadMode::Continuous,
        TenorBasisSpreadMode::SimpleAdditive,
    ] {
        let cfs = TenorIborLegCashFlows::resolve_actual_payments(
            &irregular_coupons,
            &notionals,
            start,
            &m6,
            &disc,
            &act360,
            mode,
        )
        .unwrap();
        assert!(cfs.float_times.windows(2).all(|w| w[0] <= w[1]));
        let eq_pv = cfs.equivalent_pv(&disc, &act360).unwrap();
        assert!(
            (eq_pv - expected_leg_pv).abs() < 1e-9,
            "irregular holiday lag PV mismatch ({mode:?}): {eq_pv} vs {expected_leg_pv}"
        );
    }

    // 2. Split fixed/float payment lags (fixed=0B, float=2B) + custom US settlement calendar & Following convention.
    let ex = Date::from_ymd(2025, 6, 12).unwrap();
    let pay_us_fix = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::Following,
        lag_business_days: 0,
    };
    let pay_us_flt = SwapPayment {
        calendar: &cal_us,
        convention: BusinessDayConvention::Following,
        lag_business_days: 2,
    };
    let split_swap = DatedIborSwap::from_schedules(
        &sched6,
        &sched6,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 100_000.0,
            index: ib6.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(6),
            fixed_clock: act360.clone(),
            float_clock: act360.clone(),
            fixed_payment: pay_us_fix,
            float_payment: pay_us_flt,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();

    // Strict default transport (0B/0B on TARGET) still rejects split/custom-calendar swap.
    let strict_tr = TenorSwaptionTransport::new(
        ib3.clone(),
        ib6.clone(),
        Period::Years(1),
        Period::Months(6),
        bond_dc.clone(),
        act360.clone(),
        origin,
        act365.clone(),
    )
    .unwrap();
    assert!(matches!(
        strict_tr.section_for_swap(ex, &split_swap, &m3, &m6, &disc, &act360),
        Err(TenorVolError::UnsupportedPaymentLag)
    ));

    // Configuring split lags + US payment calendar + Following convention accepts it cleanly!
    let custom_tr = strict_tr
        .clone()
        .with_fixed_and_float_payment_lag(0, 2)
        .with_payment_calendar(cal_us.clone())
        .with_payment_convention(BusinessDayConvention::Following);
    let sec_custom = custom_tr
        .section_for_swap(ex, &split_swap, &m3, &m6, &disc, &act360)
        .unwrap();
    let actual_fair = split_swap
        .price(
            &m6,
            &disc,
            &act360,
            SwapValuationDates::at(origin),
            0.0,
            1.0,
            0.0,
        )
        .unwrap()
        .fair_fixed_rate
        .unwrap();
    assert!((sec_custom.swap_rate_final - actual_fair).abs() < 1e-13);
    assert!(
        (sec_custom.swap_rate_final - sec_custom.annuity_scaling * sec_custom.swap_rate_target)
            .abs()
            < 1e-14
    );
    let kb_atm = sec_custom
        .base_strike(sec_custom.swap_rate_final, TenorSwaptionStrikeMode::Exact)
        .unwrap();
    assert!((kb_atm - sec_custom.swap_rate_base).abs() < 1e-15);

    // 3. Irregular payment-lag mode (`with_irregular_payment_lags(true)`) handles arbitrary
    //    custom-calendar/split-lag swaps on BOTH Payer and Receiver sides + TapeVar AD parity!
    let rec_swap = DatedIborSwap::from_schedules(
        &sched6,
        &sched6,
        DatedIborSwapTerms {
            side: SwapType::Receiver,
            notional: 250_000.0,
            index: ib6.clone(),
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(6),
            fixed_clock: act360.clone(),
            float_clock: act360.clone(),
            fixed_payment: pay_us_fix,
            float_payment: pay_us_flt,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap();
    let irreg_tr = strict_tr.clone().with_irregular_payment_lags(true);
    let sec_payer = irreg_tr
        .section_for_swap(ex, &split_swap, &m3, &m6, &disc, &act360)
        .unwrap();
    let sec_rec = irreg_tr
        .section_for_swap(ex, &rec_swap, &m3, &m6, &disc, &act360)
        .unwrap();
    assert!((sec_payer.swap_rate_final - actual_fair).abs() < 1e-14);
    assert!((sec_rec.swap_rate_final - actual_fair).abs() < 1e-14);
    assert!((sec_payer.slope - sec_rec.slope).abs() < 1e-14);
    assert!((sec_payer.annuity_scaling - sec_rec.annuity_scaling).abs() < 1e-14);

    // Dual vs TapeVar AD parity on `with_irregular_payment_lags(true)` transported volatility.
    let eval_vol_dual = |rf6: Dual<1>| -> Dual<1> {
        let d_d = LinearZeroCurve {
            ref_date: origin,
            r0: Dual::from_value(0.026),
            slope: 0.0005,
        };
        let f3_d = LinearZeroCurve {
            ref_date: origin,
            r0: Dual::from_value(0.030),
            slope: 0.0007,
        };
        let f6_d = LinearZeroCurve {
            ref_date: origin,
            r0: rf6,
            slope: 0.0006,
        };
        let m3_d = IndexMarket {
            as_of: origin,
            history: &h3,
            policy: Default::default(),
            forward: &f3_d,
            curve_clock: &act365,
        };
        let m6_d = IndexMarket {
            as_of: origin,
            history: &h6,
            policy: Default::default(),
            forward: &f6_d,
            curve_clock: &act365,
        };
        let sec = irreg_tr
            .section_for_swap(ex, &split_swap, &m3_d, &m6_d, &d_d, &act360)
            .unwrap();
        sec.volatility(
            Dual::from_value(0.035),
            TenorSwaptionStrikeMode::Exact,
            |q| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: Dual::from_value(0.008) + q.strike * 0.05,
                })
            },
        )
        .unwrap()
    };
    let v_dual = eval_vol_dual(Dual::variable(0.034, 0));
    let fd_v = central_fd4(|r| eval_vol_dual(Dual::from_value(r)).val, 0.034, 1e-5);
    assert!((v_dual.d[0] - fd_v).abs() < 1e-9);

    let guard = TapeScope::guard();
    let tv_rf6 = TapeScope::with_active(|t| t.input(0.034));
    let d_tv = LinearZeroCurve {
        ref_date: origin,
        r0: TapeVar::from_f64(0.026),
        slope: 0.0005,
    };
    let f3_tv = LinearZeroCurve {
        ref_date: origin,
        r0: TapeVar::from_f64(0.030),
        slope: 0.0007,
    };
    let f6_tv = LinearZeroCurve {
        ref_date: origin,
        r0: tv_rf6,
        slope: 0.0006,
    };
    let m3_tv = IndexMarket {
        as_of: origin,
        history: &h3,
        policy: Default::default(),
        forward: &f3_tv,
        curve_clock: &act365,
    };
    let m6_tv = IndexMarket {
        as_of: origin,
        history: &h6,
        policy: Default::default(),
        forward: &f6_tv,
        curve_clock: &act365,
    };
    let sec_tv = irreg_tr
        .section_for_swap(ex, &split_swap, &m3_tv, &m6_tv, &d_tv, &act360)
        .unwrap();
    let v_tv = sec_tv
        .volatility(
            TapeVar::from_f64(0.035),
            TenorSwaptionStrikeMode::Exact,
            |q| {
                Ok(SwaptionVolQuote {
                    model: OptionletModel::Normal,
                    volatility: TapeVar::from_f64(0.008) + q.strike * 0.05,
                })
            },
        )
        .unwrap();
    let adj = TapeScope::gradient_from(v_tv);
    assert!((adj.gradient(tv_rf6) - v_dual.d[0]).abs() < 1e-11);
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn sv_cheyette_boundary_regimes_feller_violation_zero_kappa_zero_eps_v0_and_square_ift() {
    let curve = LinearZeroCurve::upward(0.032, 0.0010);
    let notional = 1_000_000.0;
    let expiry = 2.0;
    let swap_times: Vec<f64> = (0..=5).map(|i| expiry + i as f64).collect();

    // 1. Smooth Dual2 derivatives at kappa = 0.0 and epsilon_v = 0.0 (no 0/0 singularity!).
    let eval_ke = |kap: f64, eps: f64| -> f64 {
        let m = SvCheyetteModel::new_constant(kap, 0.0085, 10.0, 1.1, eps, -0.40, 5.0);
        price_sv_cheyette_european_swaption(
            &m,
            &curve,
            &SvCheyetteEuropeanSwaptionSpec {
                notional,
                expiry,
                swap_times: swap_times.clone(),
                strike: 0.042,
                is_payer: true,
            },
        )
        .unwrap()
        .price
    };
    let c_d2 = LinearZeroCurve::upward(Dual2::<2>::from_value(0.032), 0.0010);
    let m_k0_e0 = SvCheyetteModel::new_constant(
        Dual2::<2>::variable(0.0, 0),
        Dual2::<2>::from_value(0.0085),
        Dual2::<2>::from_value(10.0),
        Dual2::<2>::from_value(1.1),
        Dual2::<2>::variable(0.0, 1),
        Dual2::<2>::from_value(-0.40),
        5.0,
    );
    let jet_k0_e0 = price_sv_cheyette_european_swaption(
        &m_k0_e0,
        &c_d2,
        &SvCheyetteEuropeanSwaptionSpec {
            notional: Dual2::from_value(notional),
            expiry,
            swap_times: swap_times.clone(),
            strike: Dual2::from_value(0.042),
            is_payer: true,
        },
    )
    .unwrap()
    .price;
    assert!(jet_k0_e0.all_lanes_finite());
    // Right-hand 2nd-order finite difference at kappa = 0+ and eps = 0+:
    // f'(0+) = (-3 f(0) + 4 f(h) - f(2h)) / (2h), f''(0+) = (f(0) - 2 f(h) + f(2h)) / h^2.
    let hk = 1e-4;
    let dk_fd =
        (-3.0 * eval_ke(0.0, 0.0) + 4.0 * eval_ke(hk, 0.0) - eval_ke(2.0 * hk, 0.0)) / (2.0 * hk);
    let d2k_fd = (eval_ke(0.0, 0.0) - 2.0 * eval_ke(hk, 0.0) + eval_ke(2.0 * hk, 0.0)) / (hk * hk);
    assert!((jet_k0_e0.d1[0] - dk_fd).abs() / dk_fd.abs().max(1.0) < 1e-5);
    assert!((jet_k0_e0.d2[0][0] - d2k_fd).abs() / d2k_fd.abs().max(1.0) < 1e-3);

    let he = 1e-4;
    let de_fd =
        (-3.0 * eval_ke(0.0, 0.0) + 4.0 * eval_ke(0.0, he) - eval_ke(0.0, 2.0 * he)) / (2.0 * he);
    let d2e_fd = (eval_ke(0.0, 0.0) - 2.0 * eval_ke(0.0, he) + eval_ke(0.0, 2.0 * he)) / (he * he);
    assert!((jet_k0_e0.d1[1] - de_fd).abs() / de_fd.abs().max(1.0) < 1e-5);
    assert!((jet_k0_e0.d2[1][1] - d2e_fd).abs() / d2e_fd.abs().max(1.0) < 1e-3);

    // 2. Non-unit initial variance v0 = 1.6: exact displaced-Black at eps_v = 0 and live Dual d/dv0 in 2D HV-ADI!
    let m_v16_det = SvCheyetteModel::new_constant(0.04, 0.008, 12.0, 1.0, 0.0, 0.0, 5.0)
        .with_initial_variance(1.6);
    let rep_v16 = price_sv_cheyette_european_swaption(
        &m_v16_det,
        &curve,
        &SvCheyetteEuropeanSwaptionSpec {
            notional,
            expiry,
            swap_times: swap_times.clone(),
            strike: 0.040,
            is_payer: true,
        },
    )
    .unwrap();
    assert!((rep_v16.price - rep_v16.displaced_black_price).abs() < 1e-12);

    let small_adi = SvCheyetteAdiConfig {
        n_x: 35,
        n_v: 21,
        time_steps_per_year: 12,
        min_time_steps: 12,
        ..Default::default()
    };
    let eval_adi_v0 = |v0: f64| -> f64 {
        let m = SvCheyetteModel::new_constant(0.04, 0.0085, 10.0, 1.2, 0.55, -0.35, 5.0)
            .with_initial_variance(v0);
        price_sv_cheyette_bermudan_adi(
            &m,
            &curve,
            &SvCheyetteBermudanSpec {
                notional,
                exercise_times: vec![1.0, 2.0],
                swap_times: vec![1.0, 2.0, 3.0, 4.0],
                strike: 0.036,
                is_payer: true,
            },
            &small_adi,
        )
        .unwrap()
        .price
    };
    let c_d1 = LinearZeroCurve::upward(Dual::<1>::from_value(0.032), 0.0010);
    let m_v0_d1 = SvCheyetteModel::new_constant(
        Dual::<1>::from_value(0.04),
        Dual::<1>::from_value(0.0085),
        Dual::<1>::from_value(10.0),
        Dual::<1>::from_value(1.2),
        Dual::<1>::from_value(0.55),
        Dual::<1>::from_value(-0.35),
        5.0,
    )
    .with_initial_variance(Dual::<1>::variable(1.4, 0));
    let adi_v0_d1 = price_sv_cheyette_bermudan_adi(
        &m_v0_d1,
        &c_d1,
        &SvCheyetteBermudanSpec {
            notional: Dual::from_value(notional),
            exercise_times: vec![1.0, 2.0],
            swap_times: vec![1.0, 2.0, 3.0, 4.0],
            strike: Dual::from_value(0.036),
            is_payer: true,
        },
        &small_adi,
    )
    .unwrap()
    .price;
    let fd_v0 = central_fd4(eval_adi_v0, 1.4, 1e-4);
    assert!(
        adi_v0_d1.d[0] > 0.0 && (adi_v0_d1.d[0] - fd_v0).abs() / fd_v0.abs().max(1.0) < 1e-6,
        "2D HV-ADI d/dv0 mismatch: ad={} vs fd={fd_v0}",
        adi_v0_d1.d[0]
    );

    // 3. Feller-violated high vol-of-vol regime (2 * theta_v = 1.0 < eps_v^2 = 2.25):
    //    Riccati-Lewis vs Andersen-QE (heavy exponential branch) vs 2D HV-ADI.
    let m_feller = SvCheyetteModel::new_constant(0.04, 0.0085, 10.0, 0.50, 1.50, -0.50, 5.0);
    let pf = project_sv_cheyette_swaption(&m_feller, &curve, expiry, &swap_times).unwrap();
    let ric_f = price_sv_cheyette_european_swaption(
        &m_feller,
        &curve,
        &SvCheyetteEuropeanSwaptionSpec {
            notional,
            expiry,
            swap_times: swap_times.clone(),
            strike: pf.forward_swap_rate,
            is_payer: true,
        },
    )
    .unwrap();
    let mc_f = price_sv_cheyette_qe_mc(
        &m_feller,
        &curve,
        &SvCheyetteBermudanSpec {
            notional,
            exercise_times: vec![expiry],
            swap_times: swap_times.clone(),
            strike: pf.forward_swap_rate,
            is_payer: true,
        },
        &SvCheyetteQeMcConfig {
            n_paths: 32_768,
            steps_per_year: 32,
            min_steps: 32,
            seed: 551199,
            psi_critical: 1.5,
        },
    )
    .unwrap();
    let adi_f = price_sv_cheyette_bermudan_adi(
        &m_feller,
        &curve,
        &SvCheyetteBermudanSpec {
            notional,
            exercise_times: vec![expiry],
            swap_times: swap_times.clone(),
            strike: pf.forward_swap_rate,
            is_payer: true,
        },
        &SvCheyetteAdiConfig {
            n_x: 61,
            n_v: 33,
            time_steps_per_year: 24,
            min_time_steps: 24,
            ..Default::default()
        },
    )
    .unwrap();
    let tol_f = (4.0 * mc_f.european_std_errors[0]).max(0.025 * ric_f.price);
    assert!(
        (ric_f.price - mc_f.european_prices[0]).abs() < tol_f,
        "Feller-violated Riccati={:.2} vs QE-MC={:.2} (se={:.2})",
        ric_f.price,
        mc_f.european_prices[0],
        mc_f.european_std_errors[0]
    );
    assert!(
        (adi_f.price - ric_f.price).abs() < tol_f,
        "Feller-violated ADI={:.2} vs Riccati={:.2}",
        adi_f.price,
        ric_f.price
    );

    // 4. Square exact-fit (m == p == 4) mixed OTM receiver + OTM payer calibration to sticky-strike
    //    Bachelier vol quotes with exact 2-pass Dual2 IFT sensitivities wrt curve rate r0 AND kappa!
    let true_sq = SvCheyetteModel::new_constant(0.04, 0.0085, 12.0, 1.1, 0.52, -0.35, 2.0);
    let swap_3y = vec![2.0, 3.0, 4.0, 5.0];
    let psq = project_sv_cheyette_swaption(&true_sq, &curve, 2.0, &swap_3y).unwrap();
    let s0 = psq.forward_swap_rate;
    let sq_defs = [
        (s0 - 0.012, false), // OTM receiver
        (s0 - 0.005, false), // OTM receiver
        (s0, true),          // ATM payer
        (s0 + 0.012, true),  // OTM payer
    ];
    // Extract exact sticky-strike Bachelier normal vols from true_sq so quotes stay arbitrage-free
    // as the yield curve r0 and mean reversion kappa are perturbed.
    let sq_vols: Vec<f64> = sq_defs
        .iter()
        .map(|&(k, is_payer)| {
            let p = price_sv_cheyette_european_swaption(
                &true_sq,
                &curve,
                &SvCheyetteEuropeanSwaptionSpec {
                    notional: 1.0,
                    expiry: 2.0,
                    swap_times: swap_3y.clone(),
                    strike: k,
                    is_payer,
                },
            )
            .unwrap()
            .price;
            let unit_p = p / psq.annuity;
            brent_solve(
                |v| bachelier_price(s0, k, v, 2.0, 1.0, is_payer) - unit_p,
                1e-5,
                0.05,
                1e-14,
                120,
            )
            .unwrap()
        })
        .collect();

    let run_sq = |r0: f64, kap: f64| -> [f64; 4] {
        let c = LinearZeroCurve::upward(r0, 0.0010);
        let qs: Vec<SvCheyetteSmileQuote<f64>> = sq_defs
            .iter()
            .zip(&sq_vols)
            .map(|(&(k, is_payer), &vol)| {
                SvCheyetteSmileQuote::from_bachelier_vol(
                    &c,
                    1.0,
                    2.0,
                    swap_3y.clone(),
                    k,
                    vol,
                    100.0,
                    is_payer,
                )
                .unwrap()
            })
            .collect();
        let mut cfg = SvCheyetteCalibrationConfig::new(kap, 1.1, vec![2.0]);
        cfg.initial_sigmas = vec![0.0080];
        cfg.initial_skews = vec![9.0];
        cfg.initial_epsilon_v = 0.45;
        cfg.initial_rho_xv = -0.25;
        cfg.mode = SvCheyetteCalibrationMode::Joint;
        cfg.tol = 1e-13;
        let res = calibrate_sv_cheyette_swaption_smile(&c, &qs, &cfg).unwrap();
        [
            res.model.pillars[0].sigma,
            res.model.pillars[0].skew_b,
            res.model.epsilon_v,
            res.model.rho_xv,
        ]
    };

    let c_sq_d2 = LinearZeroCurve::upward(Dual2::<2>::variable(0.032, 0), 0.0010);
    let qs_sq_d2: Vec<SvCheyetteSmileQuote<Dual2<2>>> = sq_defs
        .iter()
        .zip(&sq_vols)
        .map(|(&(k, is_payer), &vol)| {
            SvCheyetteSmileQuote::from_bachelier_vol(
                &c_sq_d2,
                Dual2::one(),
                2.0,
                swap_3y.clone(),
                Dual2::from_value(k),
                Dual2::from_value(vol),
                100.0,
                is_payer,
            )
            .unwrap()
        })
        .collect();
    let mut cfg_sq_d2 = SvCheyetteCalibrationConfig::new(
        Dual2::<2>::variable(0.04, 1),
        Dual2::<2>::from_value(1.1),
        vec![2.0],
    );
    cfg_sq_d2.initial_sigmas = vec![0.0080];
    cfg_sq_d2.initial_skews = vec![9.0];
    cfg_sq_d2.initial_epsilon_v = 0.45;
    cfg_sq_d2.initial_rho_xv = -0.25;
    cfg_sq_d2.mode = SvCheyetteCalibrationMode::Joint;
    cfg_sq_d2.tol = 1e-13;
    let fit_sq = calibrate_sv_cheyette_swaption_smile(&c_sq_d2, &qs_sq_d2, &cfg_sq_d2).unwrap();
    assert!(fit_sq.rmse < 1e-12);

    let sq_p = [
        fit_sq.model.pillars[0].sigma,
        fit_sq.model.pillars[0].skew_b,
        fit_sq.model.epsilon_v,
        fit_sq.model.rho_xv,
    ];
    let hr = 2e-5;
    let hkap = 1e-4;
    let f00 = run_sq(0.032, 0.04);
    let fp0 = run_sq(0.032 + hr, 0.04);
    let fm0 = run_sq(0.032 - hr, 0.04);
    let f0p = run_sq(0.032, 0.04 + hkap);
    let f0m = run_sq(0.032, 0.04 - hkap);
    let fpp = run_sq(0.032 + hr, 0.04 + hkap);
    let fpm = run_sq(0.032 + hr, 0.04 - hkap);
    let fmp = run_sq(0.032 - hr, 0.04 + hkap);
    let fmm = run_sq(0.032 - hr, 0.04 - hkap);

    for k in 0..4 {
        let fd_r = (fp0[k] - fm0[k]) / (2.0 * hr);
        let fd_kap = (f0p[k] - f0m[k]) / (2.0 * hkap);
        let fd_rr = (fp0[k] - 2.0 * f00[k] + fm0[k]) / (hr * hr);
        let fd_kk = (f0p[k] - 2.0 * f00[k] + f0m[k]) / (hkap * hkap);
        let fd_rk = (fpp[k] - fpm[k] - fmp[k] + fmm[k]) / (4.0 * hr * hkap);
        assert!(
            (sq_p[k].d1[0] - fd_r).abs() / fd_r.abs().max(1.0) < 1e-5,
            "square IFT d/dr0 mismatch param {k}: {} vs {fd_r}",
            sq_p[k].d1[0]
        );
        assert!(
            (sq_p[k].d1[1] - fd_kap).abs() / fd_kap.abs().max(1.0) < 1e-5,
            "square IFT d/dkappa mismatch param {k}: {} vs {fd_kap}",
            sq_p[k].d1[1]
        );
        assert!(
            (sq_p[k].d2[0][0] - fd_rr).abs() / fd_rr.abs().max(10.0) < 5e-3,
            "square IFT d2/dr0^2 mismatch param {k}: {} vs {fd_rr}",
            sq_p[k].d2[0][0]
        );
        assert!(
            (sq_p[k].d2[1][1] - fd_kk).abs() / fd_kk.abs().max(10.0) < 5e-3,
            "square IFT d2/dkappa^2 mismatch param {k}: {} vs {fd_kk}",
            sq_p[k].d2[1][1]
        );
        assert!(
            (sq_p[k].d2[0][1] - fd_rk).abs() / fd_rk.abs().max(10.0) < 5e-3,
            "square IFT d2/(dr0 dkappa) mismatch param {k}: {} vs {fd_rk}",
            sq_p[k].d2[0][1]
        );
    }
}

#[test]
fn sv_cheyette_overdetermined_nonzero_residual_ift_all_inputs_dual_dual2_tapevar() {
    let r0_base = 0.032;
    let slope = 0.0010;
    let kappa_base = 0.04;
    let theta_v_base = 1.15;
    let swap_2y = vec![2.0, 3.0, 4.0, 5.0];
    let notional0 = 1.0;

    let curve0 = LinearZeroCurve::upward(r0_base, slope);
    let true_1p =
        SvCheyetteModel::new_constant(kappa_base, 0.0088, 14.0, theta_v_base, 0.58, -0.38, 2.0);
    let pr0 = project_sv_cheyette_swaption(&true_1p, &curve0, 2.0, &swap_2y).unwrap();
    let s0 = pr0.forward_swap_rate;
    let ks5: Vec<f64> = [-0.014, -0.007, 0.0, 0.007, 0.014]
        .iter()
        .map(|&d| s0 + d)
        .collect();
    let (_, base_ps) = price_sv_cheyette_european_swaption_strip(
        &true_1p, &curve0, notional0, 2.0, &swap_2y, &ks5, true,
    )
    .unwrap();

    // Perturb both outer wing quotes by +5 bps Bachelier normal vol to create a realistic
    // overdetermined non-zero butterfly residual (r* != 0).
    let mut mkt_perturbed = base_ps.clone();
    for &wing_idx in &[0usize, 4usize] {
        let unit_p = base_ps[wing_idx] / pr0.annuity;
        let v_imp = brent_solve(
            |v| bachelier_price(s0, ks5[wing_idx], v, 2.0, 1.0, true) - unit_p,
            1e-5,
            0.05,
            1e-14,
            120,
        )
        .unwrap();
        let bumped_unit = bachelier_price(s0, ks5[wing_idx], v_imp + 0.0005, 2.0, 1.0, true);
        mkt_perturbed[wing_idx] = notional0 * pr0.annuity * bumped_unit;
    }

    let make_cfg = |kap: f64, thv: f64| {
        let mut cfg = SvCheyetteCalibrationConfig::new(kap, thv, vec![2.0]);
        cfg.initial_sigmas = vec![0.0085];
        cfg.initial_skews = vec![12.0];
        cfg.initial_epsilon_v = 0.55;
        cfg.initial_rho_xv = -0.35;
        cfg.mode = SvCheyetteCalibrationMode::Joint;
        cfg.tol = 1e-13;
        cfg
    };

    let run_f64 =
        |r0: f64, kap: f64, thv: f64, not0: f64, k0: f64, mp0: f64, mp2: f64| -> [f64; 4] {
            let c = LinearZeroCurve::upward(r0, slope);
            let qs: Vec<SvCheyetteSmileQuote<f64>> = ks5
                .iter()
                .zip(&mkt_perturbed)
                .enumerate()
                .map(|(i, (&k, &mp))| SvCheyetteSmileQuote {
                    notional: if i == 0 { not0 } else { notional0 },
                    expiry: 2.0,
                    swap_times: swap_2y.clone(),
                    strike: if i == 0 { k0 } else { k },
                    market_price: if i == 0 {
                        mp0
                    } else if i == 2 {
                        mp2
                    } else {
                        mp
                    },
                    weight: 100.0,
                    is_payer: true,
                })
                .collect();
            let res = calibrate_sv_cheyette_swaption_smile(&c, &qs, &make_cfg(kap, thv)).unwrap();
            [
                res.model.pillars[0].sigma,
                res.model.pillars[0].skew_b,
                res.model.epsilon_v,
                res.model.rho_xv,
            ]
        };

    // 1. First-order Dual<6> and reverse-mode TapeVar IFT wrt ALL 6 external input types:
    //    (r0_curve, kappa, theta_v, notional_0, strike_0, market_price_0).
    let curve_d6 = LinearZeroCurve::upward(Dual::<6>::variable(r0_base, 0), slope);
    let qs_d6: Vec<SvCheyetteSmileQuote<Dual<6>>> = ks5
        .iter()
        .zip(&mkt_perturbed)
        .enumerate()
        .map(|(i, (&k, &mp))| SvCheyetteSmileQuote {
            notional: if i == 0 {
                Dual::<6>::variable(notional0, 3)
            } else {
                Dual::from_value(notional0)
            },
            expiry: 2.0,
            swap_times: swap_2y.clone(),
            strike: if i == 0 {
                Dual::<6>::variable(k, 4)
            } else {
                Dual::from_value(k)
            },
            market_price: if i == 0 {
                Dual::<6>::variable(mp, 5)
            } else {
                Dual::from_value(mp)
            },
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_d6 = SvCheyetteCalibrationConfig::new(
        Dual::<6>::variable(kappa_base, 1),
        Dual::<6>::variable(theta_v_base, 2),
        vec![2.0],
    );
    cfg_d6.initial_sigmas = vec![0.0085];
    cfg_d6.initial_skews = vec![12.0];
    cfg_d6.initial_epsilon_v = 0.55;
    cfg_d6.initial_rho_xv = -0.35;
    cfg_d6.mode = SvCheyetteCalibrationMode::Joint;
    cfg_d6.tol = 1e-13;
    let fit_d6 = calibrate_sv_cheyette_swaption_smile(&curve_d6, &qs_d6, &cfg_d6).unwrap();
    assert!(
        fit_d6.rmse > 1e-4,
        "expected non-zero overdetermined residual, got rmse={}",
        fit_d6.rmse
    );
    let params_d6 = [
        fit_d6.model.pillars[0].sigma,
        fit_d6.model.pillars[0].skew_b,
        fit_d6.model.epsilon_v,
        fit_d6.model.rho_xv,
    ];

    let mp0_0 = mkt_perturbed[0];
    let mp2_0 = mkt_perturbed[2];
    let k0_0 = ks5[0];
    let steps = [1e-7, 2e-6, 1e-5, 2e-6, 1e-7, 2e-7];
    let mut fd_grads = [[0.0; 6]; 4];
    for dim in 0..6 {
        let h = steps[dim];
        let bump = |s: f64| {
            run_f64(
                r0_base + if dim == 0 { s * h } else { 0.0 },
                kappa_base + if dim == 1 { s * h } else { 0.0 },
                theta_v_base + if dim == 2 { s * h } else { 0.0 },
                notional0 + if dim == 3 { s * h } else { 0.0 },
                k0_0 + if dim == 4 { s * h } else { 0.0 },
                mp0_0 + if dim == 5 { s * h } else { 0.0 },
                mp2_0,
            )
        };
        let fp = bump(1.0);
        let fm = bump(-1.0);
        for p in 0..4 {
            fd_grads[p][dim] = (fp[p] - fm[p]) / (2.0 * h);
            let ad = params_d6[p].d[dim];
            let fd = fd_grads[p][dim];
            let rel = (ad - fd).abs() / fd.abs().max(1e-4);
            assert!(
                rel < 1e-4,
                "overdetermined non-zero-residual Dual d1 mismatch param={p} input={dim}: ad={ad} vs fd={fd} (rel={rel:.3e})"
            );
        }
    }

    // Reverse-mode TapeVar AAD parity across all 6 external inputs simultaneously.
    let guard = TapeScope::guard();
    let tv_r0 = TapeScope::with_active(|t| t.input(r0_base));
    let tv_kap = TapeScope::with_active(|t| t.input(kappa_base));
    let tv_thv = TapeScope::with_active(|t| t.input(theta_v_base));
    let tv_not0 = TapeScope::with_active(|t| t.input(notional0));
    let tv_k0 = TapeScope::with_active(|t| t.input(k0_0));
    let tv_mp0 = TapeScope::with_active(|t| t.input(mp0_0));
    let curve_tv = LinearZeroCurve::upward(tv_r0, slope);
    let qs_tv: Vec<SvCheyetteSmileQuote<TapeVar>> = ks5
        .iter()
        .zip(&mkt_perturbed)
        .enumerate()
        .map(|(i, (&k, &mp))| SvCheyetteSmileQuote {
            notional: if i == 0 {
                tv_not0
            } else {
                TapeVar::from_f64(notional0)
            },
            expiry: 2.0,
            swap_times: swap_2y.clone(),
            strike: if i == 0 { tv_k0 } else { TapeVar::from_f64(k) },
            market_price: if i == 0 {
                tv_mp0
            } else {
                TapeVar::from_f64(mp)
            },
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_tv = SvCheyetteCalibrationConfig::new(tv_kap, tv_thv, vec![2.0]);
    cfg_tv.initial_sigmas = vec![0.0085];
    cfg_tv.initial_skews = vec![12.0];
    cfg_tv.initial_epsilon_v = 0.55;
    cfg_tv.initial_rho_xv = -0.35;
    cfg_tv.mode = SvCheyetteCalibrationMode::Joint;
    cfg_tv.tol = 1e-13;
    let fit_tv = calibrate_sv_cheyette_swaption_smile(&curve_tv, &qs_tv, &cfg_tv).unwrap();
    let w_obj = [100.0, 0.1, 1.0, 2.0];
    let obj_tv = fit_tv.model.pillars[0].sigma * w_obj[0]
        + fit_tv.model.pillars[0].skew_b * w_obj[1]
        + fit_tv.model.epsilon_v * w_obj[2]
        + fit_tv.model.rho_xv * w_obj[3];
    let adj = TapeScope::gradient_from(obj_tv);
    let tv_inputs = [tv_r0, tv_kap, tv_thv, tv_not0, tv_k0, tv_mp0];
    for (dim, &inp) in tv_inputs.iter().enumerate() {
        let g_tv = adj.gradient(inp);
        let g_d6: f64 = (0..4).map(|p| w_obj[p] * params_d6[p].d[dim]).sum();
        let rel = (g_tv - g_d6).abs() / g_d6.abs().max(1e-4);
        assert!(
            rel < 1e-9,
            "TapeVar vs Dual mismatch input={dim}: tv={g_tv} vs dual={g_d6} (rel={rel:.3e})"
        );
    }
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();

    // 2. Second-order Dual2 diagonal & cross Hessians wrt (market_price_0, market_price_2)
    //    on the non-zero-residual smile (including 3rd-order residual-contraction terms).
    let curve_d2_mp = LinearZeroCurve::upward(Dual2::<2>::from_value(r0_base), slope);
    let qs_d2_mp: Vec<SvCheyetteSmileQuote<Dual2<2>>> = ks5
        .iter()
        .zip(&mkt_perturbed)
        .enumerate()
        .map(|(i, (&k, &mp))| SvCheyetteSmileQuote {
            notional: Dual2::from_value(notional0),
            expiry: 2.0,
            swap_times: swap_2y.clone(),
            strike: Dual2::from_value(k),
            market_price: if i == 0 {
                Dual2::<2>::variable(mp, 0)
            } else if i == 2 {
                Dual2::<2>::variable(mp, 1)
            } else {
                Dual2::from_value(mp)
            },
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_d2_mp = SvCheyetteCalibrationConfig::new(
        Dual2::<2>::from_value(kappa_base),
        Dual2::<2>::from_value(theta_v_base),
        vec![2.0],
    );
    cfg_d2_mp.initial_sigmas = vec![0.0085];
    cfg_d2_mp.initial_skews = vec![12.0];
    cfg_d2_mp.initial_epsilon_v = 0.55;
    cfg_d2_mp.initial_rho_xv = -0.35;
    cfg_d2_mp.mode = SvCheyetteCalibrationMode::Joint;
    cfg_d2_mp.tol = 1e-13;
    let fit_d2_mp =
        calibrate_sv_cheyette_swaption_smile(&curve_d2_mp, &qs_d2_mp, &cfg_d2_mp).unwrap();
    let p_mp = [
        fit_d2_mp.model.pillars[0].sigma,
        fit_d2_mp.model.pillars[0].skew_b,
        fit_d2_mp.model.epsilon_v,
        fit_d2_mp.model.rho_xv,
    ];
    let hm = 1e-6;
    let f00 = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0,
        mp2_0,
    );
    let fp0 = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0 + hm,
        mp2_0,
    );
    let fm0 = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0 - hm,
        mp2_0,
    );
    let f0p = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0,
        mp2_0 + hm,
    );
    let f0m = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0,
        mp2_0 - hm,
    );
    let fpp = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0 + hm,
        mp2_0 + hm,
    );
    let fpm = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0 + hm,
        mp2_0 - hm,
    );
    let fmp = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0 - hm,
        mp2_0 + hm,
    );
    let fmm = run_f64(
        r0_base,
        kappa_base,
        theta_v_base,
        notional0,
        k0_0,
        mp0_0 - hm,
        mp2_0 - hm,
    );
    for p in 0..4 {
        let fd_00 = (fp0[p] - 2.0 * f00[p] + fm0[p]) / (hm * hm);
        let fd_11 = (f0p[p] - 2.0 * f00[p] + f0m[p]) / (hm * hm);
        let fd_01 = (fpp[p] - fpm[p] - fmp[p] + fmm[p]) / (4.0 * hm * hm);
        for (label, ad, fd) in [
            ("d2/dmp0^2", p_mp[p].d2[0][0], fd_00),
            ("d2/dmp2^2", p_mp[p].d2[1][1], fd_11),
            ("d2/(dmp0 dmp2)", p_mp[p].d2[0][1], fd_01),
        ] {
            let rel = (ad - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1e-4,
                "overdetermined Dual2 {label} mismatch param={p}: ad={ad} vs fd={fd} (rel={rel:.3e})"
            );
        }
    }

    // 3. Second-order Dual2 diagonal & cross Hessians wrt (r0_curve, kappa) on non-zero residual.
    let curve_d2_rk = LinearZeroCurve::upward(Dual2::<2>::variable(r0_base, 0), slope);
    let qs_d2_rk: Vec<SvCheyetteSmileQuote<Dual2<2>>> = ks5
        .iter()
        .zip(&mkt_perturbed)
        .map(|(&k, &mp)| SvCheyetteSmileQuote {
            notional: Dual2::from_value(notional0),
            expiry: 2.0,
            swap_times: swap_2y.clone(),
            strike: Dual2::from_value(k),
            market_price: Dual2::from_value(mp),
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_d2_rk = SvCheyetteCalibrationConfig::new(
        Dual2::<2>::variable(kappa_base, 1),
        Dual2::<2>::from_value(theta_v_base),
        vec![2.0],
    );
    cfg_d2_rk.initial_sigmas = vec![0.0085];
    cfg_d2_rk.initial_skews = vec![12.0];
    cfg_d2_rk.initial_epsilon_v = 0.55;
    cfg_d2_rk.initial_rho_xv = -0.35;
    cfg_d2_rk.mode = SvCheyetteCalibrationMode::Joint;
    cfg_d2_rk.tol = 1e-13;
    let fit_d2_rk =
        calibrate_sv_cheyette_swaption_smile(&curve_d2_rk, &qs_d2_rk, &cfg_d2_rk).unwrap();
    let p_rk = [
        fit_d2_rk.model.pillars[0].sigma,
        fit_d2_rk.model.pillars[0].skew_b,
        fit_d2_rk.model.epsilon_v,
        fit_d2_rk.model.rho_xv,
    ];
    let hr = 2e-6;
    let hk = 2e-4;
    let bumped = |dr, dk| {
        run_f64(
            r0_base + dr,
            kappa_base + dk,
            theta_v_base,
            notional0,
            k0_0,
            mp0_0,
            mp2_0,
        )
    };
    let (g_p0, g_m0) = (bumped(hr, 0.), bumped(-hr, 0.));
    let (g_0p, g_0m) = (bumped(0., hk), bumped(0., -hk));
    // Both quadratic truncation terms scale by four when both bumps
    // double. Cancel them without shrinking the already small price gaps.
    let mixed = |r: f64, k: f64| -> [f64; 4] {
        let (pp, pm) = (bumped(r, k), bumped(r, -k));
        let (mp, mm) = (bumped(-r, k), bumped(-r, -k));
        std::array::from_fn(|i| ((pp[i] - pm[i]) - (mp[i] - mm[i])) / (4. * r * k))
    };
    let fine = mixed(hr, hk);
    let coarse = mixed(2. * hr, 2. * hk);
    for p in 0..4 {
        let fd_rr = (g_p0[p] - 2.0 * f00[p] + g_m0[p]) / (hr * hr);
        let fd_kk = (g_0p[p] - 2.0 * f00[p] + g_0m[p]) / (hk * hk);
        let fd_rk = (4. * fine[p] - coarse[p]) / 3.;
        for (label, ad, fd) in [
            ("d2/dr0^2", p_rk[p].d2[0][0], fd_rr),
            ("d2/dkap^2", p_rk[p].d2[1][1], fd_kk),
            ("d2/(dr0 dkap)", p_rk[p].d2[0][1], fd_rk),
        ] {
            let rel = (ad - fd).abs() / fd.abs().max(1.0);
            assert!(
                rel < 1e-4,
                "overdetermined Dual2 {label} mismatch param={p}: ad={ad} vs fd={fd} (rel={rel:.3e})"
            );
        }
    }
}

#[test]
fn sv_cheyette_lewis_near_barrier_and_deep_otm_feller_monotonicity_positivity() {
    // 1. Near negative-skew upper barrier (S0 = 1%, Te = 1, sig_S = 60 bps, th_v = 0.5,
    //    eps_v = 1.2, rho = +0.5, alpha_bar = -45 => upper barrier K_max = 3.2222%).
    let curve_1pct = LinearZeroCurve::flat((1.01_f64).ln());
    let swap_1y = vec![1.0, 2.0];
    let probe = SvCheyetteModel::new_constant(0.0, 0.006, 0.0, 0.5, 1.2, 0.5, 1.0);
    let p_probe = project_sv_cheyette_swaption(&probe, &curve_1pct, 1.0, &swap_1y).unwrap();
    let q0 = p_probe.swap_rate_slope_q0;
    let gb = p_probe.bond_convexity_skew;
    let sig_r = 0.006 / q0;

    let m_neg_skew =
        SvCheyetteModel::new_constant(0.0, sig_r, (-45.0 - gb) * q0, 0.5, 1.2, 0.5, 1.0);
    let ks_upper = [0.0100, 0.0200, 0.0250, 0.0300, 0.0315, 0.0320];
    let (proj_neg, payer_upper) = price_sv_cheyette_european_swaption_strip(
        &m_neg_skew,
        &curve_1pct,
        1.0,
        1.0,
        &swap_1y,
        &ks_upper,
        true,
    )
    .unwrap();
    assert!((proj_neg.forward_swap_rate - 0.01).abs() < 1e-12);
    assert!((proj_neg.effective_skew_alpha - (-45.0)).abs() < 1e-10);
    let unit_upper: Vec<f64> = payer_upper.iter().map(|&p| p / proj_neg.annuity).collect();
    for (&k, &u_p) in ks_upper.iter().zip(&unit_upper) {
        let intr = (proj_neg.forward_swap_rate - k).max(0.0);
        assert!(
            u_p.is_finite() && u_p >= intr && u_p > 0.0,
            "near-barrier payer violated positivity at K={k}: unit_price={u_p}"
        );
    }
    for w in unit_upper.windows(2) {
        assert!(
            w[0] > w[1],
            "near-barrier payer violated strike monotonicity: {unit_upper:?}"
        );
    }
    assert!(
        unit_upper[5] < 1e-12,
        "near-barrier K=3.20% unit price should be tiny positive tail, got {}",
        unit_upper[5]
    );

    // 2. Symmetric negative-rate receiver (alpha_bar = +45, rho = -0.5, K = -1.20% near K_min = -1.2222%).
    let m_pos_skew =
        SvCheyetteModel::new_constant(0.0, sig_r, (45.0 - gb) * q0, 0.5, 1.2, -0.5, 1.0);
    let ks_lower = [-0.0120, -0.0115, -0.0100, -0.0050, 0.0000, 0.0100];
    let (proj_pos, rec_lower) = price_sv_cheyette_european_swaption_strip(
        &m_pos_skew,
        &curve_1pct,
        1.0,
        1.0,
        &swap_1y,
        &ks_lower,
        false,
    )
    .unwrap();
    assert!((proj_pos.effective_skew_alpha - 45.0).abs() < 1e-10);
    let unit_lower: Vec<f64> = rec_lower.iter().map(|&p| p / proj_pos.annuity).collect();
    for (&k, &u_p) in ks_lower.iter().zip(&unit_lower) {
        let intr = (k - proj_pos.forward_swap_rate).max(0.0);
        assert!(
            u_p.is_finite() && u_p >= intr && u_p > 0.0,
            "symmetric receiver violated positivity at K={k}: unit_price={u_p}"
        );
    }
    for w in unit_lower.windows(2) {
        assert!(
            w[0] < w[1],
            "symmetric receiver violated strike monotonicity: {unit_lower:?}"
        );
    }
    // Near-barrier negative-rate receiver at K = -1.20% is strictly positive and tiny (same order as
    // the upper-barrier payer at K = 3.20%, differing slightly due to the Girsanov drift shift sign).
    assert!(
        unit_lower[0] > 0.0
            && unit_lower[0] < 1e-12
            && (unit_lower[0] - unit_upper[5]).abs() < 0.25 * unit_upper[5],
        "payer/receiver barrier tail mismatch: rec={} vs pay={}",
        unit_lower[0],
        unit_upper[5]
    );

    // 3. Deep-OTM wing under Feller-violated SV (S0 = 3%, Te = 5, sig_S = 100 bps,
    //    th_v = 0.3, eps_v = 2.0, rho = -0.5, alpha_bar = 0) at K = 10%, 40%, 60%, 100%.
    let curve_3pct = LinearZeroCurve::flat((1.03_f64).ln());
    let swap_5y = vec![5.0, 6.0];
    let probe3 = SvCheyetteModel::new_constant(0.0, 0.01, 0.0, 0.3, 2.0, -0.5, 5.0);
    let p3 = project_sv_cheyette_swaption(&probe3, &curve_3pct, 5.0, &swap_5y).unwrap();
    let m_feller_otm = SvCheyetteModel::new_constant(
        0.0,
        0.01 / p3.swap_rate_slope_q0,
        -p3.bond_convexity_skew * p3.swap_rate_slope_q0,
        0.3,
        2.0,
        -0.5,
        5.0,
    );
    let ks_otm = [0.03, 0.10, 0.25, 0.40, 0.60, 1.00];
    let (proj_f, otm_ps) = price_sv_cheyette_european_swaption_strip(
        &m_feller_otm,
        &curve_3pct,
        1.0,
        5.0,
        &swap_5y,
        &ks_otm,
        true,
    )
    .unwrap();
    assert!((proj_f.forward_swap_rate - 0.03).abs() < 1e-12);
    assert!(proj_f.effective_skew_alpha.abs() < 1e-10);
    let unit_otm: Vec<f64> = otm_ps.iter().map(|&p| p / proj_f.annuity).collect();
    for (&k, &u_p) in ks_otm.iter().zip(&unit_otm) {
        assert!(
            u_p.is_finite() && u_p > 0.0,
            "Feller-violated deep-OTM payer must be strictly positive at K={k}: {u_p}"
        );
    }
    for w in unit_otm.windows(2) {
        assert!(
            w[0] > w[1],
            "Feller-violated deep-OTM payer violated strike monotonicity: {unit_otm:?}"
        );
    }

    // Verify Dual AD w.r.t. epsilon_v on deep-OTM K = 40% matches central FD.
    let eval_otm_eps = |ev: f64| -> f64 {
        let m = SvCheyetteModel::new_constant(
            0.0,
            0.01 / p3.swap_rate_slope_q0,
            -p3.bond_convexity_skew * p3.swap_rate_slope_q0,
            0.3,
            ev,
            -0.5,
            5.0,
        );
        price_sv_cheyette_european_swaption_strip(
            &m,
            &curve_3pct,
            1.0,
            5.0,
            &swap_5y,
            &[0.40],
            true,
        )
        .unwrap()
        .1[0]
    };
    let m_otm_d = SvCheyetteModel::new_constant(
        Dual::<1>::zero(),
        Dual::from_value(0.01 / p3.swap_rate_slope_q0),
        Dual::from_value(-p3.bond_convexity_skew * p3.swap_rate_slope_q0),
        Dual::from_value(0.3),
        Dual::<1>::variable(2.0, 0),
        Dual::from_value(-0.5),
        5.0,
    );
    let c_otm_d = LinearZeroCurve::flat(Dual::<1>::from_value((1.03_f64).ln()));
    let p_otm_d = price_sv_cheyette_european_swaption_strip(
        &m_otm_d,
        &c_otm_d,
        Dual::one(),
        5.0,
        &swap_5y,
        &[Dual::from_value(0.40)],
        true,
    )
    .unwrap()
    .1[0];
    let fd_otm_eps = central_fd4(eval_otm_eps, 2.0, 1e-4);
    assert!(
        (p_otm_d.d[0] - fd_otm_eps).abs() / fd_otm_eps.abs().max(1e-12) < 1e-6,
        "deep-OTM d/deps_v mismatch: ad={} vs fd={fd_otm_eps}",
        p_otm_d.d[0]
    );
}

#[test]
fn sv_cheyette_calibration_rejects_singular_and_boundary_clamped_systems() {
    let curve = LinearZeroCurve::upward(0.032, 0.0010);
    let swap_1y = vec![1.0, 2.0, 3.0, 4.0];
    let m_gen = SvCheyetteModel::new_constant(0.04, 0.0085, 10.0, 1.1, 0.50, -0.30, 2.0);
    let pr = project_sv_cheyette_swaption(&m_gen, &curve, 1.0, &swap_1y).unwrap();
    let s0 = pr.forward_swap_rate;
    let ks: Vec<f64> = [-0.012, -0.006, 0.0, 0.006, 0.012, 0.018]
        .iter()
        .map(|&d| s0 + d)
        .collect();
    let (_, ps) =
        price_sv_cheyette_european_swaption_strip(&m_gen, &curve, 1.0, 1.0, &swap_1y, &ks, true)
            .unwrap();
    let quotes_1y: Vec<SvCheyetteSmileQuote<f64>> = ks
        .iter()
        .zip(&ps)
        .map(|(&k, &mp)| SvCheyetteSmileQuote {
            notional: 1.0,
            expiry: 1.0,
            swap_times: swap_1y.clone(),
            strike: k,
            market_price: mp,
            weight: 100.0,
            is_payer: true,
        })
        .collect();

    // 1. Unidentifiable 2-pillar [1.0, 2.0] with 1Y-only quotes -> must return Err (singular Hessian).
    let mut cfg_2p = SvCheyetteCalibrationConfig::new(0.04, 1.1, vec![1.0, 2.0]);
    cfg_2p.initial_sigmas = vec![0.008, 0.008];
    cfg_2p.initial_skews = vec![8.0, 8.0];
    cfg_2p.mode = SvCheyetteCalibrationMode::Joint;
    assert!(
        matches!(
            calibrate_sv_cheyette_swaption_smile(&curve, &quotes_1y, &cfg_2p),
            Err(RatesError::InvalidInput(_))
        ),
        "2-pillar calibration with 1Y-only quotes must reject singular Hessian"
    );

    // 2. calibrate_rho_xv = true with fixed epsilon_v = 0.0 -> rho_xv is unidentifiable -> must return Err.
    let m_zero_eps = SvCheyetteModel::new_constant(0.04, 0.0085, 10.0, 1.1, 0.0, 0.0, 1.0);
    let (_, ps_ze) = price_sv_cheyette_european_swaption_strip(
        &m_zero_eps,
        &curve,
        1.0,
        1.0,
        &swap_1y,
        &ks[..4],
        true,
    )
    .unwrap();
    let quotes_ze: Vec<SvCheyetteSmileQuote<f64>> = ks[..4]
        .iter()
        .zip(&ps_ze)
        .map(|(&k, &mp)| SvCheyetteSmileQuote {
            notional: 1.0,
            expiry: 1.0,
            swap_times: swap_1y.clone(),
            strike: k,
            market_price: mp,
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_ze = SvCheyetteCalibrationConfig::new(0.04, 1.1, vec![1.0]);
    cfg_ze.initial_sigmas = vec![0.0080];
    cfg_ze.initial_skews = vec![9.0];
    cfg_ze.initial_epsilon_v = 0.0;
    cfg_ze.initial_rho_xv = -0.2;
    cfg_ze.calibrate_epsilon_v = false;
    cfg_ze.calibrate_rho_xv = true;
    cfg_ze.mode = SvCheyetteCalibrationMode::Joint;
    assert!(
        matches!(
            calibrate_sv_cheyette_swaption_smile(&curve, &quotes_ze, &cfg_ze),
            Err(RatesError::InvalidInput(_))
        ),
        "calibrate_rho_xv=true with fixed epsilon_v=0 must reject singular Hessian"
    );

    // 3. Boundary-clamped non-stationary fit: fixed skew_b = 0, fixed eps_v = 0.25, calibrating
    //    (sigma, rho_xv) against a steep +120 skew smile drives rho_xv into the +0.995 clamp with
    //    large residual physical gradient -> must reject cleanly (with zero leaked TapeVar ops).
    let m_steep = SvCheyetteModel::new_constant(0.04, 0.0085, 40.0, 1.1, 0.25, 0.80, 1.0);
    let (_, ps_steep) = price_sv_cheyette_european_swaption_strip(
        &m_steep,
        &curve,
        1.0,
        1.0,
        &swap_1y,
        &ks[..5],
        true,
    )
    .unwrap();
    let guard = TapeScope::guard();
    let r0_tv = TapeScope::with_active(|t| t.input(0.032));
    let curve_tv = LinearZeroCurve::upward(r0_tv, 0.0010);
    let quotes_clamped: Vec<SvCheyetteSmileQuote<TapeVar>> = ks[..5]
        .iter()
        .zip(&ps_steep)
        .map(|(&k, &mp)| SvCheyetteSmileQuote {
            notional: TapeVar::one(),
            expiry: 1.0,
            swap_times: swap_1y.clone(),
            strike: TapeVar::from_f64(k),
            market_price: TapeVar::from_f64(mp),
            weight: 100.0,
            is_payer: true,
        })
        .collect();
    let mut cfg_clamped = SvCheyetteCalibrationConfig::new(
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.1),
        vec![1.0],
    );
    cfg_clamped.initial_sigmas = vec![0.0085];
    cfg_clamped.initial_skews = vec![0.0];
    cfg_clamped.initial_epsilon_v = 0.25;
    cfg_clamped.initial_rho_xv = 0.50;
    cfg_clamped.calibrate_skews = false;
    cfg_clamped.calibrate_epsilon_v = false;
    cfg_clamped.calibrate_rho_xv = true;
    cfg_clamped.mode = SvCheyetteCalibrationMode::Joint;
    let ops_before = TapeScope::with_active(|t| t.len());
    let clamped_res =
        calibrate_sv_cheyette_swaption_smile(&curve_tv, &quotes_clamped, &cfg_clamped);
    let ops_after = TapeScope::with_active(|t| t.len());
    assert!(
        matches!(clamped_res, Err(RatesError::InvalidInput(_))),
        "boundary-clamped non-stationary calibration must be rejected, got {clamped_res:?}"
    );
    assert_eq!(
        ops_before, ops_after,
        "failed calibration leaked TapeVar ops"
    );
    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn sv_cheyette_adi_v0_ad_dual_and_tapevar_match_central_fd_tightly() {
    let curve = LinearZeroCurve::upward(0.032, 0.0010);
    let notional = 1_000_000.0;
    let adi_cfg = SvCheyetteAdiConfig {
        n_x: 35,
        n_v: 21,
        time_steps_per_year: 12,
        min_time_steps: 12,
        ..Default::default()
    };

    for &v0_test in &[0.75_f64, 1.0, 1.4] {
        let eval_berm = |v0: f64| -> f64 {
            let m = SvCheyetteModel::new_constant(0.04, 0.0085, 10.0, 1.2, 0.55, -0.35, 5.0)
                .with_initial_variance(v0);
            price_sv_cheyette_bermudan_adi(
                &m,
                &curve,
                &SvCheyetteBermudanSpec {
                    notional,
                    exercise_times: vec![1.0, 2.0],
                    swap_times: vec![1.0, 2.0, 3.0, 4.0],
                    strike: 0.036,
                    is_payer: true,
                },
                &adi_cfg,
            )
            .unwrap()
            .price
        };

        let c_d1 = LinearZeroCurve::upward(Dual::<1>::from_value(0.032), 0.0010);
        let m_d1 = SvCheyetteModel::new_constant(
            Dual::<1>::from_value(0.04),
            Dual::<1>::from_value(0.0085),
            Dual::<1>::from_value(10.0),
            Dual::<1>::from_value(1.2),
            Dual::<1>::from_value(0.55),
            Dual::<1>::from_value(-0.35),
            5.0,
        )
        .with_initial_variance(Dual::<1>::variable(v0_test, 0));
        let p_d1 = price_sv_cheyette_bermudan_adi(
            &m_d1,
            &c_d1,
            &SvCheyetteBermudanSpec {
                notional: Dual::from_value(notional),
                exercise_times: vec![1.0, 2.0],
                swap_times: vec![1.0, 2.0, 3.0, 4.0],
                strike: Dual::from_value(0.036),
                is_payer: true,
            },
            &adi_cfg,
        )
        .unwrap()
        .price;

        let fd = central_fd4(eval_berm, v0_test, 1e-4);
        assert!(
            (p_d1.d[0] - fd).abs() / fd.abs().max(1.0) < 1e-7,
            "Bermudan ADI d/dv0 mismatch at v0={v0_test}: ad={} vs fd={fd}",
            p_d1.d[0]
        );

        let guard = TapeScope::guard();
        let tv_v0 = TapeScope::with_active(|t| t.input(v0_test));
        let c_tv = LinearZeroCurve::upward(TapeVar::from_f64(0.032), 0.0010);
        let m_tv = SvCheyetteModel::new_constant(
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.0085),
            TapeVar::from_f64(10.0),
            TapeVar::from_f64(1.2),
            TapeVar::from_f64(0.55),
            TapeVar::from_f64(-0.35),
            5.0,
        )
        .with_initial_variance(tv_v0);
        let p_tv = price_sv_cheyette_bermudan_adi(
            &m_tv,
            &c_tv,
            &SvCheyetteBermudanSpec {
                notional: TapeVar::from_f64(notional),
                exercise_times: vec![1.0, 2.0],
                swap_times: vec![1.0, 2.0, 3.0, 4.0],
                strike: TapeVar::from_f64(0.036),
                is_payer: true,
            },
            &adi_cfg,
        )
        .unwrap()
        .price;
        let adj = TapeScope::gradient_from(p_tv);
        assert!(
            (adj.gradient(tv_v0) - p_d1.d[0]).abs() / p_d1.d[0].abs().max(1.0) < 1e-11,
            "Bermudan ADI TapeVar vs Dual d/dv0 mismatch at v0={v0_test}"
        );
        let mut tape: ArenaTape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn sv_cheyette_bucketed_shifted_contour_strip_parity_thin_tails_and_c2_blend() {
    let curve = LinearZeroCurve::flat((1.03_f64).ln());
    let swap_1y = vec![1.0, 2.0];

    // 1. Multi-strike OTM strips spanning wide moneyness separations: each strip entry must
    //    match single-strike pricing to < 1e-13 relative error with no cross-strike cancellation,
    //    no overflow, strict positivity (above f64 underflow), and strict monotonicity.
    let strip_cases: &[(f64, f64, &[f64], bool)] = &[
        (0.05, 0.0, &[0.09198, 0.27992, 0.47985], false),
        (0.05, 0.0, &[0.09198, 0.80], false),
        (0.15, -0.35, &[0.09199, 0.27996, 0.47992], true),
        (0.45, -0.40, &[0.09201, 0.28005, 0.48009], true),
    ];
    for &(eps_v, rho, ks, require_all_strictly_positive) in strip_cases {
        let model = SvCheyetteModel::new_constant(0.03, 0.01, 0.0, 1.0, eps_v, rho, 2.0);
        let (_, strip_prices) =
            price_sv_cheyette_european_swaption_strip(&model, &curve, 1.0, 1.0, &swap_1y, ks, true)
                .unwrap();
        let singles: Vec<f64> = ks
            .iter()
            .map(|&k| {
                price_sv_cheyette_european_swaption(
                    &model,
                    &curve,
                    &SvCheyetteEuropeanSwaptionSpec {
                        notional: 1.0,
                        expiry: 1.0,
                        swap_times: swap_1y.clone(),
                        strike: k,
                        is_payer: true,
                    },
                )
                .unwrap()
                .price
            })
            .collect();

        for (i, (&p_strip, &p_single)) in strip_prices.iter().zip(&singles).enumerate() {
            assert!(
                p_strip.is_finite() && p_single.is_finite() && p_strip >= 0.0,
                "non-finite/negative price eps_v={eps_v}, rho={rho}, K={}: strip={p_strip}, single={p_single}",
                ks[i]
            );
            if require_all_strictly_positive || i < 2 && ks[i] < 0.5 {
                assert!(
                    p_strip > 0.0,
                    "expected strictly positive tail price eps_v={eps_v}, rho={rho}, K={}: {p_strip}",
                    ks[i]
                );
            }
            let rel = if p_single > 0.0 {
                (p_strip - p_single).abs() / p_single
            } else {
                p_strip.abs()
            };
            assert!(
                rel < 1e-13,
                "strip vs single mismatch eps_v={eps_v}, rho={rho}, K={}: strip={p_strip:.16e}, single={p_single:.16e}, rel={rel:.3e}",
                ks[i]
            );
        }
        for w in strip_prices.windows(2) {
            if w[1] > 0.0 {
                assert!(
                    w[0] > w[1],
                    "strip monotonicity violated eps_v={eps_v}, rho={rho}: {strip_prices:?}"
                );
            } else {
                assert!(w[0] >= w[1]);
            }
        }
    }

    // 2. Thin negatively-correlated right tails (and symmetric left tail): strictly positive,
    //    strictly monotone, and smooth across 1.75*sig .. 8.0*sig without mid-strip cancellation.
    let probe = SvCheyetteModel::new_constant(0.0, 0.008, 0.0, 0.8, 0.80, -0.85, 1.0);
    let p_probe = project_sv_cheyette_swaption(&probe, &curve, 1.0, &swap_1y).unwrap();
    let q0 = p_probe.swap_rate_slope_q0;
    let gb = p_probe.bond_convexity_skew;
    let sig_r = 0.008 / q0;

    let tail_cases = [
        (0.80, -0.85, 0.0, true),
        (1.50, -0.95, -20.0, true),
        (0.80, 0.85, 0.0, false),
    ];
    let sig_mults = [
        1.5, 1.75, 2.0, 2.25, 3.0, 3.5, 4.5, 5.4, 5.9, 6.0, 6.1, 7.0, 8.0,
    ];
    for (eps_v, rho, alpha_bar, is_payer) in tail_cases {
        let model =
            SvCheyetteModel::new_constant(0.0, sig_r, (alpha_bar - gb) * q0, 0.8, eps_v, rho, 1.0);
        let proj = project_sv_cheyette_swaption(&model, &curve, 1.0, &swap_1y).unwrap();
        let s0 = proj.forward_swap_rate;
        let sig_tot = proj.total_normal_variance.sqrt();
        let alpha = proj.effective_skew_alpha;
        let sign = if is_payer { 1.0 } else { -1.0 };
        let ks: Vec<f64> = sig_mults
            .iter()
            .map(|&m| {
                let ell = sign * m * sig_tot;
                if alpha.abs() < 1e-12 {
                    s0 + ell
                } else {
                    s0 + (alpha * ell).exp_m1() / alpha
                }
            })
            .collect();

        let (_, strip_ps) = price_sv_cheyette_european_swaption_strip(
            &model, &curve, 1.0, 1.0, &swap_1y, &ks, is_payer,
        )
        .unwrap();
        let units: Vec<f64> = strip_ps.iter().map(|&p| p / proj.annuity).collect();
        for (i, &u) in units.iter().enumerate() {
            assert!(
                u.is_finite() && u > 0.0,
                "thin-tail price must be strictly positive (eps={eps_v}, rho={rho}, alpha={alpha_bar}, m={}): {u}",
                sig_mults[i]
            );
            let single_p = price_sv_cheyette_european_swaption(
                &model,
                &curve,
                &SvCheyetteEuropeanSwaptionSpec {
                    notional: 1.0,
                    expiry: 1.0,
                    swap_times: swap_1y.clone(),
                    strike: ks[i],
                    is_payer,
                },
            )
            .unwrap()
            .price;
            let abs_diff = (strip_ps[i] - single_p).abs();
            let rel = abs_diff / single_p;
            let tol = if sig_mults[i] >= 2.25 { 1e-13 } else { 1e-10 };
            assert!(
                rel < tol && (sig_mults[i] >= 2.25 || abs_diff < 1e-17),
                "thin-tail strip vs single mismatch (eps={eps_v}, rho={rho}, m={}): rel={rel:.3e}, abs={abs_diff:.3e}",
                sig_mults[i]
            );
        }
        for w in units.windows(2) {
            assert!(
                w[0] > w[1],
                "thin-tail strict monotonicity violated (eps={eps_v}, rho={rho}, alpha={alpha_bar}): {units:?}"
            );
        }
    }

    // 3. Smooth C^2 Dual2 curvature and TapeVar parity right across |ell| = 1.75, 2.0, 2.25 * sig_tot
    //    (including both right and left wings under eps_v = 0.65, rho = -0.40, alpha_bar = 15).
    let m_c2 = SvCheyetteModel::new_constant(0.0, sig_r, (15.0 - gb) * q0, 0.8, 0.65, -0.40, 1.0);
    let proj_c2 = project_sv_cheyette_swaption(&m_c2, &curve, 1.0, &swap_1y).unwrap();
    let s0_c2 = proj_c2.forward_swap_rate;
    let sig_c2 = proj_c2.total_normal_variance.sqrt();
    let alpha_c2 = proj_c2.effective_skew_alpha;

    for &is_payer in &[true, false] {
        let sign = if is_payer { 1.0 } else { -1.0 };
        for &m in &[1.75_f64, 2.0, 2.25] {
            let ell = sign * m * sig_c2;
            let k_val = s0_c2 + (alpha_c2 * ell).exp_m1() / alpha_c2;

            let eval_k = |k: f64| -> f64 {
                price_sv_cheyette_european_swaption(
                    &m_c2,
                    &curve,
                    &SvCheyetteEuropeanSwaptionSpec {
                        notional: 1.0,
                        expiry: 1.0,
                        swap_times: swap_1y.clone(),
                        strike: k,
                        is_payer,
                    },
                )
                .unwrap()
                .price
            };

            let c_d2 = LinearZeroCurve::flat(Dual2::<1>::from_value((1.03_f64).ln()));
            let m_d2 = SvCheyetteModel::new_constant(
                Dual2::<1>::zero(),
                Dual2::from_value(sig_r),
                Dual2::from_value((15.0 - gb) * q0),
                Dual2::from_value(0.8),
                Dual2::from_value(0.65),
                Dual2::from_value(-0.40),
                1.0,
            );
            let p_d2 = price_sv_cheyette_european_swaption(
                &m_d2,
                &c_d2,
                &SvCheyetteEuropeanSwaptionSpec {
                    notional: Dual2::one(),
                    expiry: 1.0,
                    swap_times: swap_1y.clone(),
                    strike: Dual2::<1>::variable(k_val, 0),
                    is_payer,
                },
            )
            .unwrap()
            .price;

            let hk = 1e-5;
            let fd_d1 = central_fd4(eval_k, k_val, hk);
            let fd_d2 = (eval_k(k_val + hk) - 2.0 * eval_k(k_val) + eval_k(k_val - hk)) / (hk * hk);
            let rel_d1 = (p_d2.d1[0] - fd_d1).abs() / fd_d1.abs().max(1e-8);
            let rel_d2 = (p_d2.d2[0][0] - fd_d2).abs() / fd_d2.abs().max(1e-6);
            assert!(
                rel_d1 < 1e-7,
                "blend boundary d1 mismatch (payer={is_payer}, m={m}): ad={} vs fd={fd_d1} (rel={rel_d1:.3e})",
                p_d2.d1[0]
            );
            assert!(
                rel_d2 < 1e-4,
                "blend boundary Dual2 d2 mismatch (payer={is_payer}, m={m}): ad={} vs fd={fd_d2} (rel={rel_d2:.3e})",
                p_d2.d2[0][0]
            );

            // Reverse-mode TapeVar gradient parity across the blend boundary.
            let guard = TapeScope::guard();
            let tv_k = TapeScope::with_active(|t| t.input(k_val));
            let c_tv = LinearZeroCurve::flat(TapeVar::from_f64((1.03_f64).ln()));
            let m_tv = SvCheyetteModel::new_constant(
                TapeVar::zero(),
                TapeVar::from_f64(sig_r),
                TapeVar::from_f64((15.0 - gb) * q0),
                TapeVar::from_f64(0.8),
                TapeVar::from_f64(0.65),
                TapeVar::from_f64(-0.40),
                1.0,
            );
            let p_tv = price_sv_cheyette_european_swaption(
                &m_tv,
                &c_tv,
                &SvCheyetteEuropeanSwaptionSpec {
                    notional: TapeVar::one(),
                    expiry: 1.0,
                    swap_times: swap_1y.clone(),
                    strike: tv_k,
                    is_payer,
                },
            )
            .unwrap()
            .price;
            let adj = TapeScope::gradient_from(p_tv);
            let rel_tv = (adj.gradient(tv_k) - p_d2.d1[0]).abs() / p_d2.d1[0].abs().max(1e-12);
            assert!(
                rel_tv < 1e-11,
                "blend boundary TapeVar vs Dual2 d1 mismatch (payer={is_payer}, m={m}): rel={rel_tv:.3e}"
            );
            let mut tape: ArenaTape = guard.stop().unwrap();
            tape.clear();
        }
    }

    // 4. Dual2<2> mixed Hessian wrt (strike, sigma_r) directly on |ell| = 1.75, 2.0, 2.25 * sig_tot
    //    so both ell(K) and sig_tot(sigma_r) perturb across the quintic smootherstep boundary.
    for &m in &[1.75_f64, 2.0, 2.25] {
        let ell = m * sig_c2;
        let k_val = s0_c2 + (alpha_c2 * ell).exp_m1() / alpha_c2;
        let eval_ks = |k: f64, sr: f64| -> f64 {
            let model =
                SvCheyetteModel::new_constant(0.0, sr, (15.0 - gb) * q0, 0.8, 0.65, -0.40, 1.0);
            price_sv_cheyette_european_swaption(
                &model,
                &curve,
                &SvCheyetteEuropeanSwaptionSpec {
                    notional: 1.0,
                    expiry: 1.0,
                    swap_times: swap_1y.clone(),
                    strike: k,
                    is_payer: true,
                },
            )
            .unwrap()
            .price
        };
        let c_d2 = LinearZeroCurve::flat(Dual2::<2>::from_value((1.03_f64).ln()));
        let m_d2 = SvCheyetteModel::new_constant(
            Dual2::<2>::zero(),
            Dual2::<2>::variable(sig_r, 1),
            Dual2::from_value((15.0 - gb) * q0),
            Dual2::from_value(0.8),
            Dual2::from_value(0.65),
            Dual2::from_value(-0.40),
            1.0,
        );
        let p_d2 = price_sv_cheyette_european_swaption(
            &m_d2,
            &c_d2,
            &SvCheyetteEuropeanSwaptionSpec {
                notional: Dual2::one(),
                expiry: 1.0,
                swap_times: swap_1y.clone(),
                strike: Dual2::<2>::variable(k_val, 0),
                is_payer: true,
            },
        )
        .unwrap()
        .price;
        let hk = 1e-5;
        let hs = 1e-5;
        let f00 = eval_ks(k_val, sig_r);
        let fd_ss =
            (eval_ks(k_val, sig_r + hs) - 2.0 * f00 + eval_ks(k_val, sig_r - hs)) / (hs * hs);
        let fd_ks = (eval_ks(k_val + hk, sig_r + hs)
            - eval_ks(k_val + hk, sig_r - hs)
            - eval_ks(k_val - hk, sig_r + hs)
            + eval_ks(k_val - hk, sig_r - hs))
            / (4.0 * hk * hs);
        let rel_ss = (p_d2.d2[1][1] - fd_ss).abs() / fd_ss.abs().max(1e-6);
        let rel_ks = (p_d2.d2[0][1] - fd_ks).abs() / fd_ks.abs().max(1e-6);
        assert!(
            rel_ss < 1e-4,
            "blend boundary Dual2 d2/dsigma_r^2 mismatch (m={m}): ad={} vs fd={fd_ss} (rel={rel_ss:.3e})",
            p_d2.d2[1][1]
        );
        assert!(
            rel_ks < 1e-4,
            "blend boundary Dual2 d2/(dK dsigma_r) mismatch (m={m}): ad={} vs fd={fd_ks} (rel={rel_ks:.3e})",
            p_d2.d2[0][1]
        );
    }
}

#[test]
fn qe_mc_uses_independent_antithetic_pairs_for_sampling_error() {
    let curve = LinearZeroCurve::flat(0.0);
    let sigma = 0.01;
    let model = SvCheyetteModel::new_constant(0.0, sigma, 0.0, 1.0, 0.0, 0.0, 2.0);
    let cfg = SvCheyetteQeMcConfig {
        n_paths: 4,
        steps_per_year: 1,
        min_steps: 1,
        psi_critical: 2.0,
        ..Default::default()
    };
    // One step with constant variance and zero mean reversion. For two independent
    // pair means a and b the standard error is |a - b| / 2.
    let rng = ql_mc::PhiloxRng::new(cfg.seed);
    let pairs = [0, 1].map(|i| {
        let z = rng.normal4(i, 0)[1];
        let mut swaption = 0.0;
        let mut cms = 0.0;
        for shock in [z, -z] {
            let x = sigma * shock + 0.5 * sigma * sigma;
            let df = (-0.5 * x).exp();
            let bond = (-x - 0.5 * sigma * sigma).exp();
            let pv = df * (1.0 - bond).max(0.0);
            swaption += 0.5 * pv;
            cms += 0.5 * pv / bond;
        }
        (swaption, cms)
    });
    for notional in [1.0, 1e200] {
        let swap = SvCheyetteBermudanSpec {
            notional,
            exercise_times: vec![1.0],
            swap_times: vec![1.0, 2.0],
            strike: 0.0,
            is_payer: true,
        };
        let cms =
            SvCheyetteCmsSpec::single_rate(notional, 1.0, 1.0, 1.0, vec![1.0, 2.0], 0.0, true);
        let sw = price_sv_cheyette_qe_mc(&model, &curve, &swap, &cfg).unwrap();
        let cap = price_sv_cheyette_cms_qe_mc(&model, &curve, &cms, &cfg).unwrap();
        assert_eq!(sw.bermudan_std_error, sw.european_std_errors[0]);
        let check = |price: f64, error: f64, a: f64, b: f64| {
            assert!((price / notional - 0.5 * (a + b)).abs() < 1e-15);
            assert!((error / notional - 0.5 * (a - b).abs()).abs() < 1e-15);
        };
        check(
            sw.bermudan_price,
            sw.bermudan_std_error,
            pairs[0].0,
            pairs[1].0,
        );
        check(cap.option_pv, cap.option_std_error, pairs[0].1, pairs[1].1);
    }
}

#[test]
fn qe_lsmc_handles_sparse_training_folds_and_small_positive_discounts() {
    let model = SvCheyetteModel::new_constant(0.03, 1e-20, 0.0, 1.0, 0.0, 0.0, 3.0);
    let price = |n_paths, notional, strike, discounts| {
        let swap = SvCheyetteBermudanSpec {
            notional,
            exercise_times: vec![1.0, 2.0],
            swap_times: vec![1.0, 2.0, 3.0],
            strike,
            is_payer: true,
        };
        let curve = ql_curves::DiscountCurve::new(
            Date::from_ymd(2025, 1, 2).unwrap(),
            swap.swap_times.clone(),
            discounts,
        );
        let cfg = SvCheyetteQeMcConfig {
            n_paths,
            ..Default::default()
        };
        price_sv_cheyette_qe_mc(&model, &curve, &swap, &cfg)
    };
    // Both folds, only one fold, then neither fold has fewer than eight ITM paths.
    for n_paths in [4, 14, 16] {
        for (notional, discounts, early, late) in [
            (1.0, vec![0.95, 0.90, 0.86], 0.0372_f64, 0.0142),
            (1e20, vec![1e-20, 0.99e-20, 0.90e-20], 0.0433, 0.063),
        ] {
            let pv = price(n_paths, notional, 0.03, discounts).unwrap();
            assert!((pv.european_prices[0] - early).abs() < 1e-13);
            assert!((pv.european_prices[1] - late).abs() < 1e-13);
            assert!(
                (pv.bermudan_price - early.max(late)).abs() < 1e-13,
                "{pv:?}"
            );
        }
        // Both discounted payoffs fit, but the second divided by P(0, 1) overflows.
        assert!(price(n_paths, 1e109, -0.5001, vec![1e-200, 1.0, 1.0]).is_err());
    }
}

#[test]
fn one_factor_adi_rejects_unrepresentable_grids_and_colliding_exercises() {
    let curve = LinearZeroCurve::flat(0.03);
    let model = SvCheyetteModel::new_constant(0.03, 0.01, 0.0, 1.2, 0.5, -0.3, 10.0);
    let cms = SvCheyetteCmsSpec::single_rate(1.0, 1.0, 1.0, 1.0, vec![1.0, 2.0], 0.03, true);
    for cfg in [
        SvCheyetteAdiConfig {
            min_time_steps: usize::MAX,
            ..Default::default()
        },
        SvCheyetteAdiConfig {
            n_x: usize::MAX,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            price_sv_cheyette_cms_and_spread(&model, &curve, &cms, &cfg),
            Err(RatesError::InvalidInput(_))
        ));
    }
    let swap = SvCheyetteBermudanSpec {
        notional: 1.0,
        exercise_times: vec![1., 1. + 1e-14],
        swap_times: vec![1., 2.],
        strike: 0.03,
        is_payer: true,
    };
    assert!(price_sv_cheyette_bermudan_adi(&model, &curve, &swap, &Default::default()).is_err());
    assert!(price_sv_cheyette_qe_mc(&model, &curve, &swap, &Default::default()).is_err());
}

#[test]
fn qe_mc_rejects_invalid_branch_grid_and_tail_discounts() {
    let curve = LinearZeroCurve::flat(0.03);
    let model = SvCheyetteModel::new_constant(0.03, 0.01, 0.0, 1.2, 0.5, -0.3, 10.0);
    let cms = SvCheyetteCmsSpec::single_rate(1.0, 1.0, 1.0, 1.0, vec![1.0, 2.0], 0.03, true);
    let cfg = SvCheyetteQeMcConfig {
        n_paths: 4,
        ..Default::default()
    };
    for invalid in [
        SvCheyetteQeMcConfig {
            psi_critical: 2.01,
            ..cfg
        },
        SvCheyetteQeMcConfig {
            n_paths: usize::MAX,
            ..cfg
        },
        SvCheyetteQeMcConfig {
            n_paths: usize::MAX - 1,
            ..cfg
        },
        SvCheyetteQeMcConfig {
            min_steps: usize::MAX,
            ..cfg
        },
        SvCheyetteQeMcConfig {
            steps_per_year: usize::MAX,
            ..cfg
        },
    ] {
        assert!(matches!(
            price_sv_cheyette_cms_qe_mc(&model, &curve, &cms, &invalid),
            Err(RatesError::InvalidInput(_))
        ));
    }

    let swap = SvCheyetteBermudanSpec {
        notional: 1e200,
        exercise_times: vec![0.5, 1.0],
        swap_times: cms.swap_times_1,
        strike: 0.03,
        is_payer: true,
    };
    let price = |n_paths| {
        price_sv_cheyette_qe_mc(
            &model,
            &curve,
            &swap,
            &SvCheyetteQeMcConfig { n_paths, ..cfg },
        )
    };
    assert!(matches!(
        price(usize::MAX - 1),
        Err(RatesError::InvalidInput(_))
    ));
    assert_eq!(price(5).unwrap(), price(6).unwrap());

    // P(0, 1) is representable but P(0, 2) underflows, collapsing the annuity.
    let curve = LinearZeroCurve::upward(0.0, 200.0);
    assert!(price_sv_cheyette_qe_mc(&model, &curve, &swap, &cfg).is_err());
}

#[test]
fn sv_cheyette_qe_mc_v0_not_one_small_eps_v_and_adi_large_v0() {
    let curve = LinearZeroCurve::flat(0.03_f64);
    let swap_times = vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let notional = 1_000_000.0;
    let exact_df2 = curve.discount_factor(2.0);
    let adi_cfg = SvCheyetteAdiConfig {
        n_x: 41,
        n_v: 25,
        time_steps_per_year: 16,
        min_time_steps: 16,
        ..Default::default()
    };

    for &eps_v in &[1.1e-8_f64, 1e-7, 1e-4, 1e-3, 1e-2] {
        let model = SvCheyetteModel::new_constant(0.03, 0.01, 0.0, 3.0, eps_v, -0.9, 10.0)
            .with_initial_variance(2.0);
        let proj = project_sv_cheyette_swaption(&model, &curve, 2.0, &swap_times).unwrap();
        let strike_atm = proj.forward_swap_rate;

        let riccati = price_sv_cheyette_european_swaption(
            &model,
            &curve,
            &SvCheyetteEuropeanSwaptionSpec {
                notional,
                expiry: 2.0,
                swap_times: swap_times.clone(),
                strike: strike_atm,
                is_payer: true,
            },
        )
        .unwrap();

        let mc_swaption = price_sv_cheyette_qe_mc(
            &model,
            &curve,
            &SvCheyetteBermudanSpec {
                notional,
                exercise_times: vec![2.0],
                swap_times: swap_times.clone(),
                strike: strike_atm,
                is_payer: true,
            },
            &SvCheyetteQeMcConfig {
                n_paths: 32_768,
                steps_per_year: 24,
                min_steps: 24,
                seed: 7,
                psi_critical: 1.5,
            },
        )
        .unwrap();
        assert!(mc_swaption.bermudan_price.is_finite());
        assert!(mc_swaption.bermudan_std_error.is_finite());
        assert!(mc_swaption.european_prices[0].is_finite());
        assert!(mc_swaption.discount_bond_prices[0].is_finite());
        assert!(
            (mc_swaption.discount_bond_prices[0] - exact_df2).abs() < 2e-3,
            "QE MC discount bond mismatch at eps_v={eps_v}: {} vs {exact_df2}",
            mc_swaption.discount_bond_prices[0]
        );
        let sw_diff = (mc_swaption.european_prices[0] - riccati.price).abs();
        let sw_tol = 4.0 * mc_swaption.european_std_errors[0] + 0.01 * riccati.price;
        assert!(
            sw_diff < sw_tol,
            "QE MC swaption mismatch at eps_v={eps_v}: mc={} (se={}) vs riccati={} (diff={sw_diff}, tol={sw_tol})",
            mc_swaption.european_prices[0],
            mc_swaption.european_std_errors[0],
            riccati.price
        );

        let cms_spec =
            SvCheyetteCmsSpec::single_rate(notional, 2.0, 2.0, 0.5, swap_times.clone(), 0.03, true);
        let adi_cms =
            price_sv_cheyette_cms_and_spread(&model, &curve, &cms_spec, &adi_cfg).unwrap();
        let mc_cms = price_sv_cheyette_cms_qe_mc(
            &model,
            &curve,
            &cms_spec,
            &SvCheyetteQeMcConfig {
                n_paths: 16_384,
                steps_per_year: 24,
                min_steps: 24,
                seed: 42,
                psi_critical: 1.5,
            },
        )
        .unwrap();
        assert!(mc_cms.cms_expected_rate_1.is_finite());
        assert!(mc_cms.option_pv.is_finite());
        assert!(mc_cms.option_std_error.is_finite());
        assert!(mc_cms.discount_bond_pay.is_finite());
        assert!(
            (mc_cms.discount_bond_pay - exact_df2).abs() < 2e-3,
            "QE MC CMS discount bond mismatch at eps_v={eps_v}: {} vs {exact_df2}",
            mc_cms.discount_bond_pay
        );
        assert!(
            (mc_cms.cms_expected_rate_1 - adi_cms.cms_expected_rate_1).abs() < 5e-4,
            "QE MC CMS rate mismatch at eps_v={eps_v}: mc={} vs adi={}",
            mc_cms.cms_expected_rate_1,
            adi_cms.cms_expected_rate_1
        );
        let opt_diff = (mc_cms.option_pv - adi_cms.option_pv).abs();
        let opt_tol = 4.0 * mc_cms.option_std_error + 0.02 * adi_cms.option_pv.max(1.0);
        assert!(
            opt_diff < opt_tol,
            "QE MC CMS option mismatch at eps_v={eps_v}: mc={} (se={}) vs adi={}",
            mc_cms.option_pv,
            mc_cms.option_std_error,
            adi_cms.option_pv
        );
    }

    // Large v0 > 25/3 must not panic in SvCheyetteAdiSolver::new clamp and must match Riccati/MC.
    let model_v9 = SvCheyetteModel::new_constant(0.03, 0.01, 0.0, 1.2, 0.5, -0.3, 10.0)
        .with_initial_variance(9.0);
    let berm_spec = SvCheyetteBermudanSpec {
        notional,
        exercise_times: vec![1.0],
        swap_times: vec![1.0, 2.0, 3.0],
        strike: 0.03,
        is_payer: true,
    };
    let adi_berm = price_sv_cheyette_bermudan_adi(&model_v9, &curve, &berm_spec, &adi_cfg).unwrap();
    let riccati_v9 = price_sv_cheyette_european_swaption(
        &model_v9,
        &curve,
        &SvCheyetteEuropeanSwaptionSpec {
            notional,
            expiry: 1.0,
            swap_times: vec![1.0, 2.0, 3.0],
            strike: 0.03,
            is_payer: true,
        },
    )
    .unwrap();
    assert!(adi_berm.price.is_finite() && adi_berm.price > 0.0);
    assert!(
        (adi_berm.price - riccati_v9.price).abs() / riccati_v9.price < 0.02,
        "v0=9.0 ADI swaption mismatch: adi={} vs riccati={}",
        adi_berm.price,
        riccati_v9.price
    );

    let cms_spec_v9 =
        SvCheyetteCmsSpec::single_rate(notional, 1.0, 1.0, 1.0, vec![1.0, 2.0, 3.0], 0.03, true);
    let adi_cms_v9 =
        price_sv_cheyette_cms_and_spread(&model_v9, &curve, &cms_spec_v9, &adi_cfg).unwrap();
    let mc_cms_v9 = price_sv_cheyette_cms_qe_mc(
        &model_v9,
        &curve,
        &cms_spec_v9,
        &SvCheyetteQeMcConfig {
            n_paths: 16_384,
            steps_per_year: 24,
            min_steps: 24,
            seed: 99,
            psi_critical: 1.5,
        },
    )
    .unwrap();
    assert!(adi_cms_v9.option_pv.is_finite() && adi_cms_v9.option_pv > 0.0);
    assert!(
        (adi_cms_v9.cms_expected_rate_1 - mc_cms_v9.cms_expected_rate_1).abs() < 1e-3,
        "v0=9.0 ADI vs MC CMS rate mismatch: adi={} vs mc={}",
        adi_cms_v9.cms_expected_rate_1,
        mc_cms_v9.cms_expected_rate_1
    );
}

#[test]
fn successful_calibration_keeps_only_the_final_ift_graph() {
    let times = vec![1.0, 2.0, 3.0];
    let price = price_sv_cheyette_european_swaption(
        &SvCheyetteModel::new_constant(0.03, 0.01, 0.0, 1.0, 0.0, 0.0, 1.0),
        &LinearZeroCurve::flat(0.03),
        &SvCheyetteEuropeanSwaptionSpec {
            notional: 1.0,
            expiry: 1.0,
            swap_times: times.clone(),
            strike: 0.03,
            is_payer: true,
        },
    )
    .unwrap()
    .price;

    let calibrate = |initial| {
        let _guard = TapeScope::guard();
        let rate = TapeScope::with_active(|t| t.input(0.03));
        let v = TapeVar::from_f64;
        let mut cfg = SvCheyetteCalibrationConfig::new(v(0.03), v(1.0), vec![1.0]);
        cfg.initial_sigmas = vec![initial];
        cfg.initial_skews = vec![0.0];
        cfg.initial_epsilon_v = 0.0;
        cfg.initial_rho_xv = 0.0;
        cfg.calibrate_skews = false;
        cfg.calibrate_epsilon_v = false;
        cfg.calibrate_rho_xv = false;
        let quote = SvCheyetteSmileQuote {
            notional: v(1.0),
            expiry: 1.0,
            swap_times: times.clone(),
            strike: v(0.03),
            market_price: v(price),
            weight: 1.0,
            is_payer: true,
        };
        let fit =
            calibrate_sv_cheyette_swaption_smile(&LinearZeroCurve::flat(rate), &[quote], &cfg)
                .unwrap();
        let sigma = fit.model.pillars[0].sigma;
        assert!((sigma.val() - 0.01).abs() < 1e-10);
        let len = TapeScope::with_active(|t| t.len());
        let delta = TapeScope::gradient_from(sigma).gradient(rate);
        assert!(delta.is_finite() && delta.abs() > 0.1);
        (len, delta)
    };
    let (near_len, near_delta) = calibrate(0.01);
    let (far_len, far_delta) = calibrate(0.03);
    assert!((near_delta - far_delta).abs() < 1e-9);
    assert_eq!(
        near_len, far_len,
        "primal LM trials leaked into caller tape"
    );
}

#[test]
fn cheyette_quote_builders_check_curve_and_cash_before_returning() {
    use ql_rates::Qg2fSvCalibrationQuote;
    let _guard = TapeScope::guard();
    let v = TapeVar::from_f64;
    let build = |r: TapeVar, notional: f64, strike: f64| {
        let c = LinearZeroCurve::flat(r);
        let one = SvCheyetteSmileQuote::from_bachelier_vol(
            &c,
            v(notional),
            1.,
            vec![1., 2., 3.],
            v(strike),
            v(0.01),
            1.,
            true,
        );
        let two = Qg2fSvCalibrationQuote::swaption_from_bachelier_vol(
            &c,
            &c,
            v(notional),
            1.,
            vec![1., 2., 3.],
            v(strike),
            v(0.01),
            1.,
            true,
        );
        (one, two)
    };
    for (r, notional, strike) in [(1e3, 1., 0.03), (-1e3, 1., 0.03), (0.03, f64::MAX, -2.)] {
        let rate = TapeScope::with_active(|t| t.input(r));
        let before = TapeScope::with_active(|t| t.len());
        let (one, two) = build(rate, notional, strike);
        assert!(one.is_err() && two.is_err(), "{one:?}, {two:?}");
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    // The annuity exceeds one, but the per-notional option value is well below one.
    let rate = v(0.03);
    let (one, two) = build(rate, f64::MAX, 0.03);
    let reference = build(rate, 1., 0.03).0.unwrap().market_price.val();
    for price in [one.unwrap().market_price, two.unwrap().market_price] {
        assert!(
            (price.val() / f64::MAX - reference).abs() < 1e-15,
            "{price:?}"
        );
    }
}

#[test]
fn cheyette_quote_weight_scale_preserves_fit_and_diagnostics_in_input_units() {
    let curve = LinearZeroCurve::flat(0.03);
    let times = vec![1., 2., 3.];
    let price = |sigma| {
        price_sv_cheyette_european_swaption(
            &SvCheyetteModel::new_constant(0.03, sigma, 0.0, 1.0, 0.0, 0.0, 1.),
            &curve,
            &SvCheyetteEuropeanSwaptionSpec {
                notional: 1.,
                expiry: 1.,
                swap_times: times.clone(),
                strike: 0.03,
                is_payer: true,
            },
        )
        .unwrap()
        .price
    };
    let p = price(0.01);
    let h = 1e-6;
    let vega = (price(0.01 + h) - price(0.01 - h)) / (2. * h);
    let mut cfg = SvCheyetteCalibrationConfig::new(0.03, 1., vec![1.]);
    cfg.initial_sigmas = vec![0.01];
    cfg.initial_skews = vec![0.];
    cfg.initial_epsilon_v = 0.;
    cfg.initial_rho_xv = 0.;
    cfg.calibrate_skews = false;
    cfg.calibrate_epsilon_v = false;
    cfg.calibrate_rho_xv = false;
    let quote = |weight, market_price| SvCheyetteSmileQuote {
        notional: 1.,
        expiry: 1.,
        swap_times: times.clone(),
        strike: 0.03,
        is_payer: true,
        market_price,
        weight,
    };
    for w in [1., 1e-20, 1e80] {
        let exact = calibrate_sv_cheyette_swaption_smile(&curve, &[quote(w, p)], &cfg).unwrap();
        assert!((exact.model.pillars[0].sigma - 0.01).abs() < 1e-13);
        assert!((exact.sensitivity.jvp(&[1.])[0] * vega - 1.).abs() < 1e-8);
        // For duplicate instruments a 1:2 weight ratio gives a 1:4 least-squares mean.
        let d = 1e-4;
        let qs = [quote(w, p - 4. * d), quote(2. * w, p + d)];
        let fit = calibrate_sv_cheyette_swaption_smile(&curve, &qs, &cfg).unwrap();
        assert!((fit.model.pillars[0].sigma - 0.01).abs() < 1e-13);
        assert!((fit.sensitivity.jvp(&[0., 1.])[0] * vega - 0.8).abs() < 1e-8);
        assert!((fit.residuals[0] / w - 4. * d).abs() < 1e-13);
        assert!((fit.residuals[1] / w + 2. * d).abs() < 1e-13);
        assert!((fit.rmse / w - 10_f64.sqrt() * d).abs() < 1e-13);
        assert!((fit.max_abs_error / w - 4. * d).abs() < 1e-13);
    }
    assert!(
        calibrate_sv_cheyette_swaption_smile(&curve, &[quote(1., -p), quote(1., 3. * p)], &cfg)
            .is_err()
    );
}

#[test]
fn cheyette_quote_risk_preserves_a_finite_cash_direction() {
    type D = Dual<1>;
    let c = D::from_value;
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.));
    let mut cfg = SvCheyetteCalibrationConfig::new(c(0.), c(1.5), vec![1.]);
    cfg.initial_sigmas = vec![0.012];
    cfg.initial_skews = vec![-1.];
    cfg.initial_epsilon_v = 0.;
    cfg.initial_rho_xv = 0.;
    cfg.calibrate_skews = false;
    cfg.calibrate_epsilon_v = false;
    cfg.calibrate_rho_xv = false;
    // This one-year ATM swaption has price sigma * notional / sqrt(2 pi).
    for notional in [1., 1e-304, 1e-306] {
        let cash_vega = notional / std::f64::consts::TAU.sqrt();
        let quote = SvCheyetteSmileQuote {
            notional: c(notional),
            expiry: 1.,
            swap_times: vec![1., 2.],
            strike: c(0.),
            market_price: D::variable(0.01, 0) * cash_vega,
            weight: 1.,
            is_payer: true,
        };
        let fit = calibrate_sv_cheyette_swaption_smile(&curve, &[quote], &cfg).unwrap();
        let sigma = fit.model.pillars[0].sigma;
        assert!((sigma.val - 0.01).abs() < 1e-13);
        for risk in [
            sigma.d[0],
            fit.sensitivity.jvp(&[cash_vega])[0],
            fit.sensitivity.vjp(&[cash_vega])[0],
        ] {
            assert!((risk - 1.).abs() < 1e-12, "{risk} for {notional:e}");
        }
    }
}

#[test]
fn cheyette_quote_stationarity_cannot_certify_a_strict_maximum() {
    // At sigma=1% these two residuals have cancelling vega-weighted gradients.
    let curve = LinearZeroCurve::flat(0.03);
    let quotes = [
        SvCheyetteSmileQuote {
            notional: 1.,
            expiry: 1.,
            swap_times: vec![1., 2., 3.],
            strike: 0.03_f64.exp_m1(),
            market_price: 0.0029184758530583065,
            weight: 1.,
            is_payer: true,
        },
        SvCheyetteSmileQuote {
            notional: 1.,
            expiry: 2.,
            swap_times: vec![2., 3., 4., 5.],
            strike: 0.05752769825921926,
            market_price: 0.015692620052472295,
            weight: 1.,
            is_payer: true,
        },
    ];
    let cost = |sigma| {
        let model = SvCheyetteModel::new_constant(0.03, sigma, 0., 1., 0., 0., 2.);
        quotes
            .iter()
            .map(|q| {
                let price = price_sv_cheyette_european_swaption_strip(
                    &model,
                    &curve,
                    q.notional,
                    q.expiry,
                    &q.swap_times,
                    &[q.strike],
                    true,
                )
                .unwrap()
                .1[0];
                (price - q.market_price).powi(2)
            })
            .sum::<f64>()
    };
    assert!(cost(0.0099) < cost(0.01) && cost(0.0101) < cost(0.01));
    let mut cfg = SvCheyetteCalibrationConfig::new(0.03, 1., vec![2.]);
    cfg.initial_sigmas = vec![0.01];
    cfg.initial_skews = vec![0.];
    cfg.initial_epsilon_v = 0.;
    cfg.initial_rho_xv = 0.;
    cfg.calibrate_skews = false;
    cfg.calibrate_epsilon_v = false;
    cfg.calibrate_rho_xv = false;
    assert!(calibrate_sv_cheyette_swaption_smile(&curve, &quotes, &cfg).is_err());
    cfg.initial_sigmas[0] = 0.0101;
    let valid = calibrate_sv_cheyette_swaption_smile(&curve, &quotes, &cfg).unwrap();
    assert!(cost(valid.model.pillars[0].sigma) < cost(0.01));
}

#[test]
fn cheyette_quote_risk_nets_opposing_live_directions_before_rounding() {
    fn fit<T: Real>(seed: [f64; 3], x: T) -> (T, f64) {
        let c = T::from_f64;
        let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.));
        let mut cfg = SvCheyetteCalibrationConfig::new(c(0.), c(1.5), vec![1.]);
        cfg.initial_sigmas = vec![0.012];
        cfg.initial_skews = vec![-1.];
        cfg.initial_epsilon_v = 0.;
        cfg.initial_rho_xv = 0.;
        cfg.calibrate_skews = false;
        cfg.calibrate_epsilon_v = false;
        cfg.calibrate_rho_xv = false;
        let quotes = seed.map(|d| SvCheyetteSmileQuote {
            notional: c(1.),
            expiry: 1.,
            swap_times: vec![1., 2.],
            strike: c(0.),
            is_payer: true,
            weight: 1.,
            market_price: c(0.01 / std::f64::consts::TAU.sqrt()) + (x + x * x * 0.5) * d,
        });
        let result = calibrate_sv_cheyette_swaption_smile(&curve, &quotes, &cfg).unwrap();
        (
            result.model.pillars[0].sigma,
            result.sensitivity.jvp(&seed)[0],
        )
    }
    // ATM price is sigma/sqrt(2π), so the fitted sigma depends on the
    // arithmetic mean of three identical-instrument prices.
    for seed in [[1., 1e-20, -1.], [1e16, 1., -1e16]] {
        let expected = seed[1] * std::f64::consts::TAU.sqrt() / 3.;
        let (first, jvp) = fit(seed, Dual::<1>::variable(0., 0));
        let (second, _) = fit(seed, Dual2::<1>::variable(0., 0));
        let tape = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(0.));
        let (sigma, _) = fit(seed, x);
        let (price, grad, hess) = tape.stop().unwrap().value_grad_and_hessian(&sigma, &[x]);
        assert!((price - 0.01).abs() < 1e-13);
        for actual in [
            jvp,
            first.d[0],
            second.d1[0],
            second.d2[0][0],
            grad[0],
            hess[0][0],
        ] {
            assert!(
                (actual / expected - 1.).abs() < 1e-12,
                "{seed:?} {actual:e} vs {expected:e}"
            );
        }
    }
}

#[test]
fn cheyette_quote_risk_nets_repeated_strikes_in_a_noisy_smile_hessian() {
    fn fit<T: Real>(x: T, offset: f64, prices: &[f64]) -> [T; 2] {
        let c = T::from_f64;
        let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.025));
        let mut cfg = SvCheyetteCalibrationConfig::new(c(0.03), c(1.5), vec![1.]);
        cfg.initial_sigmas = vec![0.011];
        cfg.initial_skews = vec![6.];
        cfg.initial_epsilon_v = 0.25;
        cfg.initial_rho_xv = -0.3;
        cfg.calibrate_epsilon_v = false;
        cfg.calibrate_rho_xv = false;
        let d = [offset, 0.001, 0.001, 0.001, 0.001, -offset];
        let q = STRIKES
            .iter()
            .enumerate()
            .map(|(i, &k)| SvCheyetteSmileQuote {
                notional: c(1.),
                expiry: 1.,
                swap_times: DATES.to_vec(),
                strike: c(k),
                is_payer: true,
                weight: 1.,
                market_price: c(prices[i]) + (x + x * x * 0.5) * d[i],
            })
            .collect::<Vec<_>>();
        let result = calibrate_sv_cheyette_swaption_smile(&curve, &q, &cfg).unwrap();
        let p = &result.model.pillars[0];
        [p.sigma, p.skew_b]
    }
    const DATES: [f64; 4] = [1., 2., 3., 4.];
    const STRIKES: [f64; 6] = [0.015, 0.020, 0.025, 0.030, 0.035, 0.015];
    let model = SvCheyetteModel::new_constant(0.03, 0.011, 6., 1.5, 0.25, -0.3, 1.);
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, 0.025);
    let (_, mut q) =
        price_sv_cheyette_european_swaption_strip(&model, &curve, 1., 1., &DATES, &STRIKES, true)
            .unwrap();
    // Two quotes for one instrument enter the objective through their mean.
    // Equal and opposite price shifts leave all fitted sensitivities unchanged.
    q[0] += 5e-5;
    q[5] -= 5e-5;
    let expected = fit(Dual2::<1>::variable(0., 0), 0., &q);
    let tape = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|a| a.input(0.));
    let actual = fit(x, 1e14, &q);
    let tape = tape.stop().unwrap();
    for (p, reference) in actual.iter().zip(expected) {
        let (price, grad, hess) = tape.value_grad_and_hessian(p, &[x]);
        for (a, e) in [
            (price, reference.val),
            (grad[0], reference.d1[0]),
            (hess[0][0], reference.d2[0][0]),
        ] {
            assert!((a / e - 1.).abs() < 1e-9, "{a:e} vs {e:e}");
        }
    }
}

#[test]
fn cheyette_quote_risk_preserves_mixed_terms_across_five_pillars() {
    // At zero rates and zero mean reversion with normal swap dynamics,
    // the annual ATM premiums satisfy 2π q_t² = sum_{j<=t} sigma_j².
    let tape = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|a| a.input(0.));
    let c = TapeVar::from_f64;
    let curve = ql_curves::FlatForwardCurve::new(Date::EPOCH, c(0.));
    let mut cfg = SvCheyetteCalibrationConfig::new(c(0.), c(1.5), vec![1., 2., 3., 4., 5.]);
    cfg.initial_skews = vec![-1.; 5];
    cfg.initial_epsilon_v = 0.;
    cfg.calibrate_skews = false;
    cfg.calibrate_epsilon_v = false;
    cfg.calibrate_rho_xv = false;
    let tau = std::f64::consts::TAU;
    let premium = |t: f64| 0.01 * (t / tau).sqrt();
    let shift = |t: f64| 0.001 * t;
    let quotes = cfg
        .pillar_times
        .iter()
        .map(|&t| SvCheyetteSmileQuote {
            notional: c(1.),
            expiry: t,
            swap_times: vec![t, t + 1.],
            strike: c(0.),
            is_payer: true,
            weight: 1.,
            market_price: c(premium(t)) + x * shift(t),
        })
        .collect::<Vec<_>>();
    let result = calibrate_sv_cheyette_swaption_smile(&curve, &quotes, &cfg).unwrap();
    let tape = tape.stop().unwrap();
    for p in &result.model.pillars {
        let t = p.time;
        let first = tau * (premium(t) * shift(t) - premium(t - 1.) * shift(t - 1.)) / 0.01;
        let second = (tau * (shift(t).powi(2) - shift(t - 1.).powi(2)) - first * first) / 0.01;
        let (sigma, g, h) = tape.value_grad_and_hessian(&p.sigma, &[x]);
        assert!((sigma - 0.01).abs() < 1e-13);
        assert!((g[0] - first).abs() < 1e-12);
        assert!((h[0][0] - second).abs() < 1e-12);
    }
}
