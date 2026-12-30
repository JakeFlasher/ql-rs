use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::FlatForwardCurve;
use ql_fx::{
    DatedFxDeltaDupireAdapter, DatedFxDeltaSurface, FxAtmConvention, FxDeltaBucket,
    FxDeltaConvention, FxLocalVolSource, FxSlvAdiCalibrationConfig, FxSlvAdiError,
    FxSlvHestonParams, FxSlvMcConfig, FxSlvTarfAdiConfig, FxSlvTarfSpec, FxSlvVanillaAdiConfig,
    FxSmileConvention, FxSmileDate, FxSmileInterpolation, FxSmileQuote, FxSmileTimeTail,
    FxSurfaceTerms, FxTarfBarrierMonitoring, FxTarfDirection, FxTarfSpotBarrier,
    FxVannaVolgaDupireSurface, FxVannaVolgaSmile, TargetRedemptionStyle, garman_kohlhagen_price,
    try_calibrate_fx_slv_adi, try_diagnose_fx_slv_sticky_delta, try_gatheral_dupire_local_vol,
    try_price_fx_slv_tarf_adi, try_price_fx_slv_tarf_adi_at, try_price_fx_slv_tarf_mc,
    try_price_fx_slv_vanilla_adi, try_price_fx_slv_vanilla_mc,
};
use ql_time::{Date, DayCounter};
use ql_vol::implied_black_vol;
use std::f64::consts::PI;

// =============================================================================
// Independent Heston COS Reference Pricer (for Pure Heston SLV Limiting Case)
// =============================================================================

#[derive(Clone, Copy)]
struct Cpx(f64, f64);

impl Cpx {
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn exp(self) -> Self {
        let r = self.0.exp();
        Self(r * self.1.cos(), r * self.1.sin())
    }
    fn ln(self) -> Self {
        Self(self.0.hypot(self.1).ln(), self.1.atan2(self.0))
    }
    fn sqrt(self) -> Self {
        let r = self.0.hypot(self.1);
        let re = (0.5 * (r + self.0)).max(0.0).sqrt();
        let im = (0.5 * (r - self.0)).max(0.0).sqrt().copysign(self.1);
        Self(re, im)
    }
}

/// Exact Fang-Oosterlee COS European option price under pure Heston (Albrecher et al. formulation).
#[allow(clippy::too_many_arguments)]
fn heston_cos_price(
    spot: f64,
    strike: f64,
    expiry: f64,
    r_dom: f64,
    r_for: f64,
    v0: f64,
    kappa: f64,
    theta: f64,
    xi: f64,
    rho: f64,
    is_call: bool,
) -> f64 {
    let n = 160usize;
    let carry = r_dom - r_for;
    let x = (spot / strike).ln();
    let c1 = carry * expiry + (1.0 - (-kappa * expiry).exp()) * (theta - v0) / (2.0 * kappa)
        - 0.5 * theta * expiry;
    let c2 = 1.0 / (8.0 * kappa.powi(3))
        * (xi
            * expiry
            * kappa
            * (-kappa * expiry).exp()
            * (v0 - theta)
            * (8.0 * kappa * rho - 4.0 * xi)
            + kappa * rho * xi * (1.0 - (-kappa * expiry).exp()) * (16.0 * theta - 8.0 * v0)
            + 2.0
                * theta
                * kappa
                * expiry
                * (-4.0 * kappa * rho * xi + xi * xi + 4.0 * kappa * kappa)
            + xi * xi
                * ((theta - 2.0 * v0) * (-2.0 * kappa * expiry).exp()
                    + theta * (6.0 * (-kappa * expiry).exp() - 7.0)
                    + 2.0 * v0)
            + 8.0 * kappa * kappa * (v0 - theta) * (1.0 - (-kappa * expiry).exp()));
    let half_w = 12.0 * c2.abs().max(1e-4).sqrt();
    let a = c1 - half_w;
    let b = c1 + half_w;
    let bma = b - a;

    let chi = |k: usize, c: f64, d: f64| -> f64 {
        let kp = k as f64 * PI / bma;
        let num = ((kp * (d - a)).cos() * d.exp() - (kp * (c - a)).cos() * c.exp())
            + kp * ((kp * (d - a)).sin() * d.exp() - (kp * (c - a)).sin() * c.exp());
        num / (1.0 + kp * kp)
    };
    let psi = |k: usize, c: f64, d: f64| -> f64 {
        if k == 0 {
            d - c
        } else {
            let kp = k as f64 * PI / bma;
            ((kp * (d - a)).sin() - (kp * (c - a)).sin()) / kp
        }
    };

    let cf = |u: f64| -> Cpx {
        let iu = Cpx(0.0, u);
        let d_term = Cpx(kappa, -rho * xi * u);
        let disc = d_term
            .mul(d_term)
            .add(Cpx(u * u, u).mul(Cpx(xi * xi, 0.0)))
            .sqrt();
        let g = d_term.sub(disc).div(d_term.add(disc));
        let exp_dt = disc.mul(Cpx(-expiry, 0.0)).exp();
        let one_m_ge = Cpx(1.0, 0.0).sub(g.mul(exp_dt));
        let one_m_g = Cpx(1.0, 0.0).sub(g);
        let c_val = iu.mul(Cpx(carry * expiry, 0.0)).add(
            Cpx(kappa * theta / (xi * xi), 0.0).mul(
                d_term
                    .sub(disc)
                    .mul(Cpx(expiry, 0.0))
                    .sub(Cpx(2.0, 0.0).mul(one_m_ge.div(one_m_g).ln())),
            ),
        );
        let d_val = d_term
            .sub(disc)
            .div(Cpx(xi * xi, 0.0))
            .mul(Cpx(1.0, 0.0).sub(exp_dt).div(one_m_ge));
        c_val.add(d_val.mul(Cpx(v0, 0.0))).exp()
    };

    let mut sum = 0.0;
    for k in 0..n {
        let u = k as f64 * PI / bma;
        let uk = if is_call {
            2.0 / bma * (chi(k, 0.0, b) - psi(k, 0.0, b))
        } else {
            2.0 / bma * (-chi(k, a, 0.0) + psi(k, a, 0.0))
        };
        let phase = Cpx(0.0, u * (x - a)).exp();
        let re = cf(u).mul(phase).0;
        let w = if k == 0 { 0.5 } else { 1.0 };
        sum += w * re * uk;
    }
    (strike * (-r_dom * expiry).exp() * sum).max(0.0)
}

// =============================================================================
// 1. Forward PDE Conservation, Positivity, CIR Variance Parity & Feller Violation
// =============================================================================

#[test]
fn forward_fp_mass_conservation_positivity_and_cir_variance_parity() {
    let flat_lv = |_t: f64, _s: f64| Ok(0.14);

    // Case A: Standard Feller-satisfied FX Heston parameters (2*kappa*theta = 0.08 > xi^2 = 0.04).
    let p_feller_ok = FxSlvHestonParams {
        spot: 1.10,
        r_dom: 0.03,
        r_for: 0.01,
        v0: 0.025,
        kappa: 2.0,
        theta: 0.020,
        vol_of_vol: 0.20,
        rho: -0.45,
        mixing_factor: 1.0,
    };
    let cfg = FxSlvAdiCalibrationConfig {
        nx: 71,
        nv: 41,
        nt: 45,
        rannacher_steps: 2,
        predictor_corrector_steps: 2,
        leverage_prob_eps: 1e-4,
    };
    let cal_ok = try_calibrate_fx_slv_adi(&p_feller_ok, 1.0, &flat_lv, &cfg).unwrap();
    assert!((cal_ok.total_mass - 1.0).abs() < 1e-12);
    assert!(cal_ok.min_terminal_density() >= 0.0);
    for (idx, &m) in cal_ok.slice_masses.iter().enumerate() {
        assert!(
            (m - 1.0).abs() < 1e-12,
            "Feller-ok slice {idx} mass drift: {m}"
        );
    }
    for (idx, (&disc_v, &exact_v)) in cal_ok
        .slice_variance_means
        .iter()
        .zip(cal_ok.slice_cir_means.iter())
        .enumerate()
    {
        let rel_err = (disc_v - exact_v).abs() / exact_v;
        assert!(
            rel_err < 0.02,
            "Feller-ok slice {idx} CIR mean parity: disc={disc_v}, exact={exact_v}, rel={rel_err}"
        );
    }

    // Case B: Strongly Feller-violated parameters (2*kappa*theta = 0.03 << xi^2 = 0.3025).
    let p_feller_viol = FxSlvHestonParams {
        spot: 1.15,
        r_dom: 0.04,
        r_for: 0.015,
        v0: 0.02,
        kappa: 1.0,
        theta: 0.015,
        vol_of_vol: 0.55,
        rho: -0.60,
        mixing_factor: 1.0,
    };
    let cal_viol = try_calibrate_fx_slv_adi(&p_feller_viol, 1.0, &flat_lv, &cfg).unwrap();
    assert!((cal_viol.total_mass - 1.0).abs() < 1e-12);
    assert!(cal_viol.min_terminal_density() >= 0.0);
    for &m in &cal_viol.slice_masses {
        assert!((m - 1.0).abs() < 1e-12, "Feller-violated slice mass={m}");
    }
    // Even under severe Feller violation (2*kappa*theta << xi^2), semi-infinite left-tail
    // cell capacity tracks the exact CIR variance mean closely across the entire horizon.
    let term_disc = *cal_viol.slice_variance_means.last().unwrap();
    let term_exact = *cal_viol.slice_cir_means.last().unwrap();
    assert!(
        (term_disc - term_exact).abs() / term_exact < 0.02,
        "Feller-violated terminal CIR mean: disc={term_disc}, exact={term_exact}"
    );
}

// =============================================================================
// 2. Limiting Cases: Pure Local Vol (eta_mix = 0) and Pure Heston (L ~= 1)
// =============================================================================

#[test]
fn limiting_case_pure_local_vol_exact_leverage_and_repricing() {
    let spot = 1.10;
    let r_dom = 0.03;
    let r_for = 0.01;
    let expiry = 1.0;
    let quote = FxSmileQuote {
        atm_vol: 0.12,
        rr_25d: -0.02,
        bf_25d: 0.008,
    };
    let dupire = FxVannaVolgaDupireSurface::try_from_flat_quote(spot, r_dom, r_for, quote).unwrap();

    // Unit-mean variance (v0 = theta = 1.0) with eta_mix = 0 => L(S, t) === sigma_Dupire(t, S).
    let p_unit = FxSlvHestonParams {
        spot,
        r_dom,
        r_for,
        v0: 1.0,
        kappa: 1.5,
        theta: 1.0,
        vol_of_vol: 0.4,
        rho: -0.5,
        mixing_factor: 0.0,
    };
    let cfg = FxSlvAdiCalibrationConfig {
        nx: 71,
        nv: 15,
        nt: 40,
        ..Default::default()
    };
    let cal_unit = try_calibrate_fx_slv_adi(&p_unit, expiry, &dupire, &cfg).unwrap();
    assert!((cal_unit.total_mass - 1.0).abs() < 1e-12);
    assert!(cal_unit.min_terminal_density() >= 0.0);
    for (m, &t) in cal_unit.times.iter().enumerate() {
        for (i, &s) in cal_unit.spot_grid.iter().enumerate() {
            let expected_lv = dupire.local_vol(t, s).unwrap();
            let got_l = cal_unit.leverage_slices[m][i];
            assert!(
                (got_l - expected_lv).abs() < 1e-12,
                "pure LV unit-var mismatch at (t={t}, S={s}): L={got_l}, dupire={expected_lv}"
            );
        }
    }

    // General v0 != theta with eta_mix = 0 => L(S, t) * sqrt(E[v_t]) === sigma_Dupire(t, S).
    let p_gen = FxSlvHestonParams {
        v0: 0.02,
        theta: 0.04,
        ..p_unit
    };
    let cal_gen = try_calibrate_fx_slv_adi(&p_gen, expiry, &dupire, &cfg).unwrap();
    for (m, &t) in cal_gen.times.iter().enumerate() {
        let ev = p_gen.theta + (p_gen.v0 - p_gen.theta) * (-p_gen.kappa * t).exp();
        for (i, &s) in cal_gen.spot_grid.iter().enumerate() {
            let expected_lv = dupire.local_vol(t, s).unwrap();
            let eff = cal_gen.leverage_slices[m][i] * ev.sqrt();
            assert!(
                (eff - expected_lv).abs() < 1e-12,
                "pure LV general-var mismatch at (t={t}, S={s}): eff={eff}, dupire={expected_lv}"
            );
        }
    }

    // Pure LV vanilla ADI vs QE-MC parity on the skewed FX smile.
    let v_cfg = FxSlvVanillaAdiConfig {
        nx: 91,
        nv: 15,
        nt: 50,
    };
    let mc_cfg = FxSlvMcConfig {
        n_paths: 40_000,
        steps_per_year: 80,
        seed: 101,
    };
    for &(k, is_call) in &[(1.03, false), (1.10, true), (1.18, true)] {
        let adi = try_price_fx_slv_vanilla_adi(&cal_gen, k, expiry, is_call, &v_cfg).unwrap();
        let mc = try_price_fx_slv_vanilla_mc(&cal_gen, k, expiry, is_call, &mc_cfg).unwrap();
        let tol = (4.0 * mc.std_error).max(5e-4);
        assert!(
            (adi.price - mc.price).abs() < tol,
            "pure LV vanilla parity K={k}: adi={}, mc={}, se={}",
            adi.price,
            mc.price,
            mc.std_error
        );
    }
}

#[test]
fn limiting_case_pure_heston_recovers_unit_leverage_and_cos_prices() {
    let spot = 1.10;
    let r_dom = 0.03;
    let r_for = 0.01;
    let expiry = 1.0;
    let p = FxSlvHestonParams {
        spot,
        r_dom,
        r_for,
        v0: 0.0225,
        kappa: 2.0,
        theta: 0.0225,
        vol_of_vol: 0.28,
        rho: -0.45,
        mixing_factor: 1.0,
    };

    // Exact Heston total variance w(t, y) via COS + Black inversion, then Gatheral Dupire local vol.
    let heston_w = |t: f64, y: f64| -> f64 {
        let t_eff = t.max(0.015);
        let fwd = spot * ((r_dom - r_for) * t_eff).exp();
        let k = fwd * y.exp();
        let is_call = y >= 0.0;
        let px = heston_cos_price(
            spot,
            k,
            t_eff,
            r_dom,
            r_for,
            p.v0,
            p.kappa,
            p.theta,
            p.vol_of_vol,
            p.rho,
            is_call,
        );
        let undisc = px * (r_dom * t_eff).exp();
        let iv = implied_black_vol(fwd, k, t_eff, undisc, is_call).unwrap();
        iv * iv * t_eff
    };
    let dupire_heston = |t: f64, s: f64| -> Result<f64, FxSlvAdiError> {
        let t_eff = t.clamp(0.02, expiry);
        let fwd = spot * ((r_dom - r_for) * t_eff).exp();
        // Avoid inverting vanishing wing prices for the earliest difference
        // stencil. All original leverage and COS comparisons remain interior.
        let wing = (4.0 * p.v0.sqrt() * (t_eff - 0.005).sqrt()).min(0.5);
        let y = (s / fwd).ln().clamp(-wing, wing);
        let w0 = heston_w(t_eff, y);
        let dy = 0.01;
        let wp = heston_w(t_eff, y + dy);
        let wm = heston_w(t_eff, y - dy);
        let dw_dy = (wp - wm) / (2.0 * dy);
        let d2w_dy2 = (wp - 2.0 * w0 + wm) / (dy * dy);
        let dt = 0.005;
        let dw_dt = (heston_w(t_eff + dt, y) - heston_w(t_eff - dt, y)) / (2.0 * dt);
        try_gatheral_dupire_local_vol(t_eff, y, w0, dw_dt, dw_dy, d2w_dy2)
    };

    let cfg = FxSlvAdiCalibrationConfig {
        nx: 81,
        nv: 41,
        nt: 50,
        rannacher_steps: 2,
        predictor_corrector_steps: 2,
        leverage_prob_eps: 1e-3,
    };
    let cal = try_calibrate_fx_slv_adi(&p, expiry, &dupire_heston, &cfg).unwrap();
    assert!((cal.total_mass - 1.0).abs() < 1e-12);

    // Calibrated leverage L(t, S) must stay close to 1.0 across interior (t, S).
    for &t_probe in &[0.25, 0.5, 0.9] {
        for &s_probe in &[1.02, 1.10, 1.18] {
            let l_val = cal.leverage(t_probe, s_probe);
            assert!(
                (l_val - 1.0).abs() < 0.04,
                "pure Heston leverage at (t={t_probe}, S={s_probe}) expected ~1.0, got {l_val}"
            );
        }
    }

    // Backward 2D SLV ADI must match exact Heston COS across strikes.
    let v_cfg = FxSlvVanillaAdiConfig {
        nx: 91,
        nv: 41,
        nt: 50,
    };
    for &(k, is_call) in &[(1.00, false), (1.10, true), (1.20, true)] {
        let slv = try_price_fx_slv_vanilla_adi(&cal, k, expiry, is_call, &v_cfg).unwrap();
        let cos = heston_cos_price(
            spot,
            k,
            expiry,
            r_dom,
            r_for,
            p.v0,
            p.kappa,
            p.theta,
            p.vol_of_vol,
            p.rho,
            is_call,
        );
        assert!(
            (slv.price - cos).abs() < 5e-4,
            "pure Heston SLV vs COS at K={k}: slv={}, cos={cos}",
            slv.price
        );
    }
}

// =============================================================================
// 3. Vanilla FX Smile Repricing Parity (VV & DatedFxDeltaSurface) + Sticky Delta
// =============================================================================

#[test]
fn fx_smile_repricing_parity_and_sticky_delta_mixing_diagnostics() {
    let spot = 1.10;
    let r_dom = 0.03;
    let r_for = 0.01;
    let expiry = 1.0;
    let quote = FxSmileQuote {
        atm_vol: 0.13,
        rr_25d: -0.025,
        bf_25d: 0.008,
    };
    let smile = FxVannaVolgaSmile::new(spot, r_dom, r_for, expiry, quote);
    let dupire = FxVannaVolgaDupireSurface::try_from_smile(smile).unwrap();

    // Strong negative correlation aligned with FX put skew so SV takes over skew as eta_mix -> 1.
    let base_params = FxSlvHestonParams {
        spot,
        r_dom,
        r_for,
        v0: 0.0169,
        kappa: 1.5,
        theta: 0.0169,
        vol_of_vol: 0.45,
        rho: -0.70,
        mixing_factor: 0.6,
    };
    let cal_cfg = FxSlvAdiCalibrationConfig {
        nx: 81,
        nv: 41,
        nt: 50,
        rannacher_steps: 2,
        predictor_corrector_steps: 2,
        leverage_prob_eps: 1e-4,
    };
    let v_cfg = FxSlvVanillaAdiConfig {
        nx: 91,
        nv: 41,
        nt: 50,
    };
    let mc_cfg = FxSlvMcConfig {
        n_paths: 50_000,
        steps_per_year: 100,
        seed: 77,
    };

    let cal = try_calibrate_fx_slv_adi(&base_params, expiry, &dupire, &cal_cfg).unwrap();
    assert!((cal.total_mass - 1.0).abs() < 1e-12);

    // Reprice 25D put, ATM call, and 25D call: ADI vs QE-MC vs input smile.
    for &(k, is_call, label) in &[
        (smile.k1, false, "25D put"),
        (smile.k2, true, "ATM call"),
        (smile.k3, true, "25D call"),
    ] {
        let mkt_vol = dupire.implied_vol(expiry, k).unwrap();
        let mkt_px = garman_kohlhagen_price(spot, k, mkt_vol, expiry, r_dom, r_for, is_call);
        let adi = try_price_fx_slv_vanilla_adi(&cal, k, expiry, is_call, &v_cfg).unwrap();
        let mc = try_price_fx_slv_vanilla_mc(&cal, k, expiry, is_call, &mc_cfg).unwrap();
        let mc_tol = (4.0 * mc.std_error).max(6e-4);
        assert!(
            (adi.price - mc.price).abs() < mc_tol,
            "{label} ADI vs MC: adi={}, mc={}, se={}",
            adi.price,
            mc.price,
            mc.std_error
        );
        assert!(
            (adi.price - mkt_px).abs() < 1.2e-3,
            "{label} ADI vs input smile: adi={}, mkt={mkt_px}",
            adi.price
        );
    }

    // Sticky-delta vs SLV dynamical vanilla delta across eta_mix in {0.0, 0.5, 1.0}.
    let diags = try_diagnose_fx_slv_sticky_delta(
        &smile,
        &base_params,
        smile.k2,
        &[0.0, 0.5, 1.0],
        &cal_cfg,
        &v_cfg,
    )
    .unwrap();
    assert_eq!(diags.len(), 3);
    for d in &diags {
        assert!(
            (d.slv_price - d.market_price).abs() < 1.2e-3,
            "eta={} failed to reprice ATM market: slv={}, mkt={}",
            d.mixing_factor,
            d.slv_price,
            d.market_price
        );
    }
    // Negative skew => positive sticky-delta spot-vol slope => sticky_delta > BS > pure LV!
    assert!(diags[0].smile_spot_slope > 0.0);
    assert!(diags[0].sticky_delta_spot_delta > diags[0].bs_spot_delta);
    assert!(
        diags[0].slv_spot_delta < diags[0].bs_spot_delta,
        "pure LV delta ({}) should lie below BS delta ({}) under negative skew",
        diags[0].slv_spot_delta,
        diags[0].bs_spot_delta
    );
    // Increasing SV mixing moves SLV spot delta monotonically from LV toward sticky-delta.
    assert!(
        diags[0].slv_spot_delta < diags[1].slv_spot_delta
            && diags[1].slv_spot_delta < diags[2].slv_spot_delta,
        "SLV delta should increase monotonically with eta_mix: {:?}",
        diags.iter().map(|d| d.slv_spot_delta).collect::<Vec<_>>()
    );
}

#[test]
fn dated_fx_delta_surface_dupire_adapter_calibrates_and_reprices() {
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let d_6m = Date::from_ymd(2026, 7, 2).unwrap();
    let d_1y = Date::from_ymd(2027, 1, 2).unwrap();
    let conv = FxSmileConvention {
        delta: FxDeltaConvention::Spot,
        atm: FxAtmConvention::DeltaNeutral,
        atm_delta: None,
    };
    let terms = FxSurfaceTerms {
        reference: ref_date,
        clock: DayCounter::Act365Fixed,
        short: conv,
        switch: None,
        strike_interpolation: FxSmileInterpolation::NaturalCubic,
        flat_wings: true,
        time_tail: FxSmileTimeTail::FlatVolatility,
    };
    let surface = DatedFxDeltaSurface::new(
        terms,
        vec![
            FxSmileDate {
                expiry: d_6m,
                delivery: d_6m,
            },
            FxSmileDate {
                expiry: d_1y,
                delivery: d_1y,
            },
        ],
        vec![
            FxDeltaBucket::Put(-0.25),
            FxDeltaBucket::Atm,
            FxDeltaBucket::Call(0.25),
        ],
        vec![vec![0.135, 0.120, 0.115], vec![0.140, 0.125, 0.118]],
    )
    .unwrap();

    let spot = 1.12;
    let r_dom = 0.03;
    let r_for = 0.01;
    let dom = FlatForwardCurve::new(ref_date, r_dom);
    let for_c = FlatForwardCurve::new(ref_date, r_for);
    let adapter = DatedFxDeltaDupireAdapter::try_new(&surface, spot, &dom, &for_c).unwrap();

    let p = FxSlvHestonParams {
        spot,
        r_dom,
        r_for,
        v0: 0.0156,
        kappa: 1.5,
        theta: 0.0156,
        vol_of_vol: 0.35,
        rho: -0.45,
        mixing_factor: 0.5,
    };
    let cal_cfg = FxSlvAdiCalibrationConfig {
        nx: 71,
        nv: 31,
        nt: 40,
        ..Default::default()
    };
    let cal = try_calibrate_fx_slv_adi(&p, 1.0, &adapter, &cal_cfg).unwrap();
    assert!((cal.total_mass - 1.0).abs() < 1e-12);

    let v_cfg = FxSlvVanillaAdiConfig {
        nx: 81,
        nv: 31,
        nt: 40,
    };
    let atm_k = spot * ((r_dom - r_for) * 1.0_f64).exp();
    let mkt_vol = adapter.implied_vol(1.0, atm_k).unwrap();
    let mkt_px = garman_kohlhagen_price(spot, atm_k, mkt_vol, 1.0, r_dom, r_for, true);
    let adi = try_price_fx_slv_vanilla_adi(&cal, atm_k, 1.0, true, &v_cfg).unwrap();
    assert!(
        (adi.price - mkt_px).abs() < 1.5e-3,
        "DatedFxDeltaSurface SLV repricing: adi={}, mkt={mkt_px}",
        adi.price
    );
}

// =============================================================================
// 4. 3D (x, v, A) FX TARF PDE/ADI vs Companion Heston-SLV QE-MC Parity
// =============================================================================

#[test]
fn tarf_3d_adi_single_fixing_forward_and_settlement_lag_parity() {
    let spot = 1.12;
    let r_dom = 0.04;
    let r_for = 0.015;
    let p = FxSlvHestonParams {
        spot,
        r_dom,
        r_for,
        v0: 0.0225,
        kappa: 1.5,
        theta: 0.0225,
        vol_of_vol: 0.35,
        rho: -0.4,
        mixing_factor: 0.8,
    };
    let flat_lv = |_t: f64, _s: f64| Ok(0.15);
    let cal = try_calibrate_fx_slv_adi(
        &p,
        1.0,
        &flat_lv,
        &FxSlvAdiCalibrationConfig {
            nx: 61,
            nv: 25,
            nt: 30,
            ..Default::default()
        },
    )
    .unwrap();

    // Uncapped 1x 1-fixing TARF with settlement lag = exact discounted forward N * e^{-r_d t_settle} * (F(t_fix) - K).
    let t_fix = 0.75;
    let t_settle = 0.90;
    let k = 1.10;
    let notional = 1_000_000.0;
    let spec = FxSlvTarfSpec {
        notional,
        strike: k,
        target_cap: 50.0,
        initial_accumulated_gain: 0.0,
        direction: FxTarfDirection::Bullish,
        upside_leverage: 1.0,
        downside_leverage: 1.0,
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: None,
        fixing_times: vec![t_fix],
        settlement_times: vec![t_settle],
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 0.0,
    };
    let adi = try_price_fx_slv_tarf_adi(
        &cal,
        &spec,
        &FxSlvTarfAdiConfig {
            nx: 71,
            nv: 21,
            na: 5,
            steps_per_fixing: 12,
            rannacher_steps: 2,
        },
    )
    .unwrap();
    let fwd = spot * ((r_dom - r_for) * t_fix).exp();
    let exact_npv = notional * (-r_dom * t_settle).exp() * (fwd - k);
    let exact_delta = notional * (-r_dom * t_settle).exp() * ((r_dom - r_for) * t_fix).exp();
    assert!(
        (adi.npv - exact_npv).abs() < 2.0e-4 * notional,
        "1-fixing forward lag parity: adi={}, exact={exact_npv}",
        adi.npv
    );
    assert!(
        (adi.delta - exact_delta).abs() < 2.0e-3 * notional,
        "1-fixing delta parity: adi={}, exact={exact_delta}",
        adi.delta
    );
}

#[test]
fn tarf_3d_adi_vs_slv_qe_mc_parity_across_ko_modes_directions_caps_and_barriers() {
    let spot = 1.10;
    let r_dom = 0.03;
    let r_for = 0.01;
    let expiry = 1.0;
    let quote = FxSmileQuote {
        atm_vol: 0.14,
        rr_25d: -0.02,
        bf_25d: 0.008,
    };
    let dupire = FxVannaVolgaDupireSurface::try_from_flat_quote(spot, r_dom, r_for, quote).unwrap();
    let p = FxSlvHestonParams {
        spot,
        r_dom,
        r_for,
        v0: 0.0196,
        kappa: 1.6,
        theta: 0.0196,
        vol_of_vol: 0.40,
        rho: -0.50,
        mixing_factor: 0.75,
    };
    let cal = try_calibrate_fx_slv_adi(
        &p,
        expiry,
        &dupire,
        &FxSlvAdiCalibrationConfig {
            nx: 71,
            nv: 31,
            nt: 40,
            ..Default::default()
        },
    )
    .unwrap();

    let adi_cfg = FxSlvTarfAdiConfig {
        nx: 71,
        nv: 21,
        na: 21,
        steps_per_fixing: 8,
        rannacher_steps: 2,
    };
    let mc_cfg = FxSlvMcConfig {
        n_paths: 60_000,
        steps_per_year: 100,
        seed: 2026,
    };

    let fixings = vec![0.25, 0.50, 0.75, 1.00];
    let settles = vec![0.27, 0.52, 0.77, 1.02];

    // A) All 3 ORE/market KO modes (Bullish, 2x leveraged downside, settlement lag).
    let mut mode_prices = [0.0; 3];
    for (idx, style) in [
        TargetRedemptionStyle::FullCoupon,
        TargetRedemptionStyle::ExactCap,
        TargetRedemptionStyle::ZeroKnockout,
    ]
    .into_iter()
    .enumerate()
    {
        let spec = FxSlvTarfSpec {
            notional: 1.0,
            strike: 1.11,
            target_cap: 0.09,
            initial_accumulated_gain: 0.0,
            direction: FxTarfDirection::Bullish,
            upside_leverage: 1.0,
            downside_leverage: 2.0,
            fixing_cap: None,
            fixing_floor: None,
            spot_barrier: None,
            fixing_times: fixings.clone(),
            settlement_times: settles.clone(),
            redemption_style: style,
            smoothing_eps: 0.0,
        };
        let adi = try_price_fx_slv_tarf_adi(&cal, &spec, &adi_cfg).unwrap();
        let mc = try_price_fx_slv_tarf_mc(&cal, &spec, &mc_cfg).unwrap();
        mode_prices[idx] = adi.npv;
        let tol = (4.5 * mc.std_error).max(2.0e-3);
        assert!(
            (adi.npv - mc.npv).abs() < tol,
            "Bullish {style:?} 3D ADI vs SLV QE-MC: adi={}, mc={}, se={}, diff={}",
            adi.npv,
            mc.npv,
            mc.std_error,
            (adi.npv - mc.npv).abs()
        );
    }
    // Economic ordering: FullCoupon > ExactCap > ZeroKnockout.
    assert!(
        mode_prices[0] > mode_prices[1] && mode_prices[1] > mode_prices[2],
        "expected FullCoupon > ExactCap > ZeroKnockout, got {mode_prices:?}"
    );

    // B) Bearish direction + asymmetric upside/downside leverage + per-fixing cap & floor + seasoned A0.
    let spec_bear = FxSlvTarfSpec {
        notional: 1.0,
        strike: 1.12,
        target_cap: 0.12,
        initial_accumulated_gain: 0.025,
        direction: FxTarfDirection::Bearish,
        upside_leverage: 1.25,
        downside_leverage: 2.0,
        fixing_cap: Some(0.06),
        fixing_floor: Some(-0.14),
        spot_barrier: None,
        fixing_times: fixings.clone(),
        settlement_times: settles.clone(),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 0.0,
    };
    let adi_bear_cfg = FxSlvTarfAdiConfig {
        nx: 81,
        nv: 21,
        na: 31,
        steps_per_fixing: 10,
        rannacher_steps: 2,
    };
    let adi_bear = try_price_fx_slv_tarf_adi(&cal, &spec_bear, &adi_bear_cfg).unwrap();
    let mc_bear = try_price_fx_slv_tarf_mc(&cal, &spec_bear, &mc_cfg).unwrap();
    let tol_bear = (4.5 * mc_bear.std_error).max(2.0e-3);
    assert!(
        (adi_bear.npv - mc_bear.npv).abs() < tol_bear,
        "Bearish cap/floor/seasoned 3D ADI vs MC: adi={}, mc={}, se={}",
        adi_bear.npv,
        mc_bear.npv,
        mc_bear.std_error
    );

    // C) Discrete spot KO barrier (up-and-out at H = 1.24).
    let spec_disc_ko = FxSlvTarfSpec {
        notional: 1.0,
        strike: 1.10,
        target_cap: 0.12,
        initial_accumulated_gain: 0.0,
        direction: FxTarfDirection::Bullish,
        upside_leverage: 1.0,
        downside_leverage: 1.5,
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: Some(FxTarfSpotBarrier {
            level: 1.24,
            is_up_and_out: true,
            monitoring: FxTarfBarrierMonitoring::DiscreteAtFixings,
        }),
        fixing_times: fixings.clone(),
        settlement_times: Vec::new(),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 0.0,
    };
    let adi_dko = try_price_fx_slv_tarf_adi(&cal, &spec_disc_ko, &adi_cfg).unwrap();
    let mc_dko = try_price_fx_slv_tarf_mc(&cal, &spec_disc_ko, &mc_cfg).unwrap();
    let tol_dko = (4.5 * mc_dko.std_error).max(2.0e-3);
    assert!(
        (adi_dko.npv - mc_dko.npv).abs() < tol_dko,
        "Discrete KO barrier TARF 3D ADI vs MC: adi={}, mc={}, se={}",
        adi_dko.npv,
        mc_dko.npv,
        mc_dko.std_error
    );

    // D) Continuous spot KO barrier (down-and-out at H = 0.94) with Dirichlet V = 0.
    let spec_cont_ko = FxSlvTarfSpec {
        notional: 1.0,
        strike: 1.10,
        target_cap: 0.12,
        initial_accumulated_gain: 0.0,
        direction: FxTarfDirection::Bullish,
        upside_leverage: 1.0,
        downside_leverage: 2.0,
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: Some(FxTarfSpotBarrier {
            level: 0.94,
            is_up_and_out: false,
            monitoring: FxTarfBarrierMonitoring::Continuous,
        }),
        fixing_times: fixings,
        settlement_times: Vec::new(),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 0.0,
    };
    let adi_cko = try_price_fx_slv_tarf_adi(&cal, &spec_cont_ko, &adi_cfg).unwrap();
    let mc_cko = try_price_fx_slv_tarf_mc(&cal, &spec_cont_ko, &mc_cfg).unwrap();
    let tol_cko = (4.5 * mc_cko.std_error).max(2.5e-3);
    assert!(
        (adi_cko.npv - mc_cko.npv).abs() < tol_cko,
        "Continuous KO barrier TARF 3D ADI vs MC: adi={}, mc={}, se={}",
        adi_cko.npv,
        mc_cko.npv,
        mc_cko.std_error
    );
    assert!(mc_cko.barrier_knockout_probability > 0.05);

    // E) Pure local-vol limit (eta_mix = 0.0) 3D TARF ADI vs QE-MC parity & multi-tenor VV smile.
    let multi_dupire = FxVannaVolgaDupireSurface::try_from_quotes(
        spot,
        r_dom,
        r_for,
        vec![
            (
                0.25,
                FxSmileQuote {
                    atm_vol: 0.125,
                    rr_25d: -0.015,
                    bf_25d: 0.006,
                },
            ),
            (
                0.50,
                FxSmileQuote {
                    atm_vol: 0.135,
                    rr_25d: -0.020,
                    bf_25d: 0.007,
                },
            ),
            (
                1.00,
                FxSmileQuote {
                    atm_vol: 0.145,
                    rr_25d: -0.025,
                    bf_25d: 0.009,
                },
            ),
        ],
    )
    .unwrap();
    let p_lv = FxSlvHestonParams {
        mixing_factor: 0.0,
        ..p
    };
    let cal_lv = try_calibrate_fx_slv_adi(
        &p_lv,
        expiry,
        &multi_dupire,
        &FxSlvAdiCalibrationConfig {
            nx: 61,
            nv: 15,
            nt: 40,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((cal_lv.total_mass - 1.0).abs() < 1e-12);
    let spec_lv = FxSlvTarfSpec {
        notional: 1.0,
        strike: 1.11,
        target_cap: 0.09,
        initial_accumulated_gain: 0.0,
        direction: FxTarfDirection::Bullish,
        upside_leverage: 1.0,
        downside_leverage: 2.0,
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: None,
        fixing_times: vec![0.25, 0.50, 0.75, 1.00],
        settlement_times: Vec::new(),
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 0.0,
    };
    let adi_lv = try_price_fx_slv_tarf_adi(&cal_lv, &spec_lv, &adi_cfg).unwrap();
    let mc_lv = try_price_fx_slv_tarf_mc(&cal_lv, &spec_lv, &mc_cfg).unwrap();
    let tol_lv = (4.5 * mc_lv.std_error).max(2.0e-3);
    assert!(
        (adi_lv.npv - mc_lv.npv).abs() < tol_lv,
        "Pure-LV multi-tenor TARF ADI vs MC: adi={}, mc={}, se={}",
        adi_lv.npv,
        mc_lv.npv,
        mc_lv.std_error
    );
}

// =============================================================================
// 5. <T: Real> AD (Dual & TapeVar) vs Central Finite Differences + Tape Rollback
// =============================================================================

#[test]
fn ad_dual_and_tapevar_parity_vs_central_fd_on_slv_vanilla_and_3d_tarf() {
    let cal_cfg = FxSlvAdiCalibrationConfig {
        nx: 25,
        nv: 13,
        nt: 10,
        rannacher_steps: 2,
        predictor_corrector_steps: 2,
        leverage_prob_eps: 1e-3,
    };
    let v_cfg = FxSlvVanillaAdiConfig {
        nx: 29,
        nv: 13,
        nt: 12,
    };
    let tarf_cfg = FxSlvTarfAdiConfig {
        nx: 29,
        nv: 11,
        na: 11,
        steps_per_fixing: 4,
        rannacher_steps: 2,
    };

    // --- Part A: Forward Dual AD on full SLV calibration + vanilla pricing ---
    // Test smile & curve & Heston correlation sensitivities (fixed primal calibration mesh)
    // AND frozen-leverage (spot, v0, strike) dynamical Greeks via Dual vs central FD.
    let eval_vanilla_full =
        |atm: f64, rr: f64, bf: f64, rho: f64, r_dom: f64, r_for: f64, k: f64| {
            let q = FxSmileQuote {
                atm_vol: atm,
                rr_25d: rr,
                bf_25d: bf,
            };
            let dup =
                FxVannaVolgaDupireSurface::try_from_flat_quote(1.10, r_dom, r_for, q).unwrap();
            let p = FxSlvHestonParams {
                spot: 1.10,
                r_dom,
                r_for,
                v0: 0.0196,
                kappa: 1.5,
                theta: 0.0196,
                vol_of_vol: 0.35,
                rho,
                mixing_factor: 0.7,
            };
            let cal = try_calibrate_fx_slv_adi(&p, 0.75, &dup, &cal_cfg).unwrap();
            try_price_fx_slv_vanilla_adi(&cal, k, 0.75, true, &v_cfg)
                .unwrap()
                .price
        };

    type D7 = Dual<7>;
    let spot0 = 1.10;
    let strike0 = 1.12;
    let rd0 = 0.03;
    let rf0 = 0.01;
    let v0_0 = 0.0196;
    let atm0 = 0.14;
    let rr0 = -0.015;
    let bf0 = 0.005;
    let rho0 = -0.45;

    let d_atm = D7::variable(atm0, 0);
    let d_rr = D7::variable(rr0, 1);
    let d_bf = D7::variable(bf0, 2);
    let d_rho = D7::variable(rho0, 3);
    let d_rd = D7::variable(rd0, 4);
    let d_rf = D7::variable(rf0, 5);
    let d_strike = D7::variable(strike0, 6);
    let d_quote = FxSmileQuote {
        atm_vol: d_atm,
        rr_25d: d_rr,
        bf_25d: d_bf,
    };
    let d_dup =
        FxVannaVolgaDupireSurface::try_from_flat_quote(D7::from_f64(spot0), d_rd, d_rf, d_quote)
            .unwrap();
    let d_params = FxSlvHestonParams {
        spot: D7::from_f64(spot0),
        r_dom: d_rd,
        r_for: d_rf,
        v0: D7::from_f64(v0_0),
        kappa: D7::from_f64(1.5),
        theta: D7::from_f64(0.0196),
        vol_of_vol: D7::from_f64(0.35),
        rho: d_rho,
        mixing_factor: D7::from_f64(0.7),
    };
    let d_cal = try_calibrate_fx_slv_adi(&d_params, 0.75, &d_dup, &cal_cfg).unwrap();
    let d_van = try_price_fx_slv_vanilla_adi(&d_cal, d_strike, 0.75, true, &v_cfg).unwrap();

    let h = 1e-5;
    let fd_vanilla = [
        (
            "atm_vol",
            (eval_vanilla_full(atm0 + h, rr0, bf0, rho0, rd0, rf0, strike0)
                - eval_vanilla_full(atm0 - h, rr0, bf0, rho0, rd0, rf0, strike0))
                / (2.0 * h),
        ),
        (
            "rr_25d",
            (eval_vanilla_full(atm0, rr0 + h, bf0, rho0, rd0, rf0, strike0)
                - eval_vanilla_full(atm0, rr0 - h, bf0, rho0, rd0, rf0, strike0))
                / (2.0 * h),
        ),
        (
            "bf_25d",
            (eval_vanilla_full(atm0, rr0, bf0 + h, rho0, rd0, rf0, strike0)
                - eval_vanilla_full(atm0, rr0, bf0 - h, rho0, rd0, rf0, strike0))
                / (2.0 * h),
        ),
        (
            "rho",
            (eval_vanilla_full(atm0, rr0, bf0, rho0 + h, rd0, rf0, strike0)
                - eval_vanilla_full(atm0, rr0, bf0, rho0 - h, rd0, rf0, strike0))
                / (2.0 * h),
        ),
        (
            "r_dom",
            (eval_vanilla_full(atm0, rr0, bf0, rho0, rd0 + h, rf0, strike0)
                - eval_vanilla_full(atm0, rr0, bf0, rho0, rd0 - h, rf0, strike0))
                / (2.0 * h),
        ),
        (
            "r_for",
            (eval_vanilla_full(atm0, rr0, bf0, rho0, rd0, rf0 + h, strike0)
                - eval_vanilla_full(atm0, rr0, bf0, rho0, rd0, rf0 - h, strike0))
                / (2.0 * h),
        ),
        (
            "strike",
            (eval_vanilla_full(atm0, rr0, bf0, rho0, rd0, rf0, strike0 + h)
                - eval_vanilla_full(atm0, rr0, bf0, rho0, rd0, rf0, strike0 - h))
                / (2.0 * h),
        ),
    ];
    for (idx, (&ad_g, &(name, fd_g))) in d_van.price.d.iter().zip(fd_vanilla.iter()).enumerate() {
        let tol = 5e-5 * (1.0 + fd_g.abs());
        assert!(
            (ad_g - fd_g).abs() < tol,
            "Dual full-SLV vanilla Greek[{idx}] `{name}` mismatch: ad={ad_g}, fd={fd_g}"
        );
    }

    // Frozen-leverage Dual AD for dynamical (spot, v0, strike) matches central FD & PDE readout.
    let base_cal_f64 = {
        let q = FxSmileQuote {
            atm_vol: atm0,
            rr_25d: -0.02,
            bf_25d: 0.008,
        };
        let dup = FxVannaVolgaDupireSurface::try_from_flat_quote(spot0, rd0, rf0, q).unwrap();
        let p = FxSlvHestonParams {
            spot: spot0,
            r_dom: rd0,
            r_for: rf0,
            v0: v0_0,
            kappa: 1.5,
            theta: 0.0196,
            vol_of_vol: 0.35,
            rho: rho0,
            mixing_factor: 0.7,
        };
        try_calibrate_fx_slv_adi(&p, 0.75, &dup, &cal_cfg).unwrap()
    };
    let d3_cal = ql_fx::FxSlvAdiCalibration {
        params: FxSlvHestonParams {
            spot: Dual::<3>::from_f64(spot0),
            r_dom: Dual::<3>::from_f64(rd0),
            r_for: Dual::<3>::from_f64(rf0),
            v0: Dual::<3>::from_f64(v0_0),
            kappa: Dual::<3>::from_f64(1.5),
            theta: Dual::<3>::from_f64(0.0196),
            vol_of_vol: Dual::<3>::from_f64(0.35),
            rho: Dual::<3>::from_f64(rho0),
            mixing_factor: Dual::<3>::from_f64(0.7),
        },
        expiry: base_cal_f64.expiry,
        times: base_cal_f64.times.clone(),
        log_spot_grid: base_cal_f64.log_spot_grid.clone(),
        spot_grid: base_cal_f64.spot_grid.clone(),
        dx: base_cal_f64.dx.clone(),
        z_grid: base_cal_f64.z_grid.clone(),
        dz: base_cal_f64.dz.clone(),
        v_grid: base_cal_f64.v_grid.clone(),
        leverage_slices: base_cal_f64
            .leverage_slices
            .iter()
            .map(|r| r.iter().map(|&v| Dual::<3>::from_f64(v)).collect())
            .collect(),
        terminal_density_xz: base_cal_f64
            .terminal_density_xz
            .iter()
            .map(|&v| Dual::<3>::from_f64(v))
            .collect(),
        marginal_log_spot_density: base_cal_f64
            .marginal_log_spot_density
            .iter()
            .map(|&v| Dual::<3>::from_f64(v))
            .collect(),
        conditional_variance_terminal: base_cal_f64
            .conditional_variance_terminal
            .iter()
            .map(|&v| Dual::<3>::from_f64(v))
            .collect(),
        slice_masses: base_cal_f64
            .slice_masses
            .iter()
            .map(|&v| Dual::<3>::from_f64(v))
            .collect(),
        slice_variance_means: base_cal_f64
            .slice_variance_means
            .iter()
            .map(|&v| Dual::<3>::from_f64(v))
            .collect(),
        slice_cir_means: base_cal_f64
            .slice_cir_means
            .iter()
            .map(|&v| Dual::<3>::from_f64(v))
            .collect(),
        total_mass: Dual::<3>::from_f64(base_cal_f64.total_mass),
    };
    let d3_van = ql_fx::try_price_fx_slv_vanilla_adi_at(
        &d3_cal,
        Dual::<3>::variable(spot0, 0),
        Dual::<3>::variable(v0_0, 1),
        Dual::<3>::variable(strike0, 2),
        0.75,
        true,
        &v_cfg,
    )
    .unwrap();
    let van_f64 = |es: f64, ev0: f64, k: f64| {
        ql_fx::try_price_fx_slv_vanilla_adi_at(&base_cal_f64, es, ev0, k, 0.75, true, &v_cfg)
            .unwrap()
            .price
    };
    let fd_dyn_spot =
        (van_f64(spot0 + h, v0_0, strike0) - van_f64(spot0 - h, v0_0, strike0)) / (2.0 * h);
    let fd_dyn_v0 =
        (van_f64(spot0, v0_0 + h, strike0) - van_f64(spot0, v0_0 - h, strike0)) / (2.0 * h);
    let fd_dyn_k =
        (van_f64(spot0, v0_0, strike0 + h) - van_f64(spot0, v0_0, strike0 - h)) / (2.0 * h);
    assert!((d3_van.price.d[0] - fd_dyn_spot).abs() < 1e-7);
    assert!((d3_van.price.d[1] - fd_dyn_v0).abs() < 1e-6);
    assert!((d3_van.price.d[2] - fd_dyn_k).abs() < 1e-7);
    assert!((d3_van.delta.val - d3_van.price.d[0]).abs() < 1e-12);
    assert!((d3_van.dv0.val - d3_van.price.d[1]).abs() < 1e-12);

    // --- Part B: Reverse TapeVar AD on 3D (x, v, A) FX TARF ADI ---

    // Lift calibrated primal surface into generic <T: Real> with fixed calibrated leverage
    // so reverse AD differentiates through 3D TARF rollback + PCHIP jump + quadratic readout.
    let eval_tarf_f64 = |es: f64, ev0: f64, k: f64, cap: f64, lev_dn: f64, rd: f64| {
        let mut cal = base_cal_f64.clone();
        cal.params.r_dom = rd;
        let spec = FxSlvTarfSpec {
            notional: 1.0,
            strike: k,
            target_cap: cap,
            initial_accumulated_gain: 0.0,
            direction: FxTarfDirection::Bullish,
            upside_leverage: 1.0,
            downside_leverage: lev_dn,
            fixing_cap: None,
            fixing_floor: None,
            spot_barrier: None,
            fixing_times: vec![0.25, 0.50, 0.75],
            settlement_times: vec![0.27, 0.52, 0.77],
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-4,
        };
        try_price_fx_slv_tarf_adi_at(&cal, es, ev0, &spec, &tarf_cfg)
            .unwrap()
            .npv
    };

    let k_t = 1.105;
    let cap_t = 0.085;
    let ldn_t = 2.0;

    // Check report.delta and report.gamma against finite differences on spot.
    let base_rep = {
        let spec = FxSlvTarfSpec {
            notional: 1.0,
            strike: k_t,
            target_cap: cap_t,
            initial_accumulated_gain: 0.0,
            direction: FxTarfDirection::Bullish,
            upside_leverage: 1.0,
            downside_leverage: ldn_t,
            fixing_cap: None,
            fixing_floor: None,
            spot_barrier: None,
            fixing_times: vec![0.25, 0.50, 0.75],
            settlement_times: vec![0.27, 0.52, 0.77],
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 1e-4,
        };
        try_price_fx_slv_tarf_adi(&base_cal_f64, &spec, &tarf_cfg).unwrap()
    };
    let hs = 1e-4;
    let fd_delta = (eval_tarf_f64(spot0 + hs, v0_0, k_t, cap_t, ldn_t, rd0)
        - eval_tarf_f64(spot0 - hs, v0_0, k_t, cap_t, ldn_t, rd0))
        / (2.0 * hs);
    let fd_gamma = (eval_tarf_f64(spot0 + hs, v0_0, k_t, cap_t, ldn_t, rd0) - 2.0 * base_rep.npv
        + eval_tarf_f64(spot0 - hs, v0_0, k_t, cap_t, ldn_t, rd0))
        / (hs * hs);
    assert!(
        (base_rep.delta - fd_delta).abs() < 1e-5 * (1.0 + fd_delta.abs()),
        "TARF PDE delta={} vs fd={fd_delta}",
        base_rep.delta
    );
    assert!(
        (base_rep.gamma - fd_gamma).abs() < 1e-2 * (1.0 + fd_gamma.abs()),
        "TARF PDE gamma={} vs fd={fd_gamma}",
        base_rep.gamma
    );

    // Reverse TapeVar AD check on 3D TARF ADI.
    let _guard = TapeScope::guard();
    let (tv_spot, tv_v0, tv_strike, tv_cap, tv_ldn, tv_rd) = TapeScope::with_active(|t| {
        (
            t.input(spot0),
            t.input(v0_0),
            t.input(k_t),
            t.input(cap_t),
            t.input(ldn_t),
            t.input(rd0),
        )
    });

    let tv_cal = ql_fx::FxSlvAdiCalibration {
        params: FxSlvHestonParams {
            spot: TapeVar::from_f64(spot0),
            r_dom: tv_rd,
            r_for: TapeVar::from_f64(rf0),
            v0: TapeVar::from_f64(v0_0),
            kappa: TapeVar::from_f64(base_cal_f64.params.kappa),
            theta: TapeVar::from_f64(base_cal_f64.params.theta),
            vol_of_vol: TapeVar::from_f64(base_cal_f64.params.vol_of_vol),
            rho: TapeVar::from_f64(base_cal_f64.params.rho),
            mixing_factor: TapeVar::from_f64(base_cal_f64.params.mixing_factor),
        },
        expiry: base_cal_f64.expiry,
        times: base_cal_f64.times.clone(),
        log_spot_grid: base_cal_f64.log_spot_grid.clone(),
        spot_grid: base_cal_f64.spot_grid.clone(),
        dx: base_cal_f64.dx.clone(),
        z_grid: base_cal_f64.z_grid.clone(),
        dz: base_cal_f64.dz.clone(),
        v_grid: base_cal_f64.v_grid.clone(),
        leverage_slices: base_cal_f64
            .leverage_slices
            .iter()
            .map(|row| row.iter().map(|&v| TapeVar::from_f64(v)).collect())
            .collect(),
        terminal_density_xz: base_cal_f64
            .terminal_density_xz
            .iter()
            .map(|&v| TapeVar::from_f64(v))
            .collect(),
        marginal_log_spot_density: base_cal_f64
            .marginal_log_spot_density
            .iter()
            .map(|&v| TapeVar::from_f64(v))
            .collect(),
        conditional_variance_terminal: base_cal_f64
            .conditional_variance_terminal
            .iter()
            .map(|&v| TapeVar::from_f64(v))
            .collect(),
        slice_masses: base_cal_f64
            .slice_masses
            .iter()
            .map(|&v| TapeVar::from_f64(v))
            .collect(),
        slice_variance_means: base_cal_f64
            .slice_variance_means
            .iter()
            .map(|&v| TapeVar::from_f64(v))
            .collect(),
        slice_cir_means: base_cal_f64
            .slice_cir_means
            .iter()
            .map(|&v| TapeVar::from_f64(v))
            .collect(),
        total_mass: TapeVar::from_f64(base_cal_f64.total_mass),
    };
    let tv_spec = FxSlvTarfSpec {
        notional: TapeVar::one(),
        strike: tv_strike,
        target_cap: tv_cap,
        initial_accumulated_gain: TapeVar::zero(),
        direction: FxTarfDirection::Bullish,
        upside_leverage: TapeVar::one(),
        downside_leverage: tv_ldn,
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: None,
        fixing_times: vec![0.25, 0.50, 0.75],
        settlement_times: vec![0.27, 0.52, 0.77],
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 1e-4,
    };
    let tv_rep =
        try_price_fx_slv_tarf_adi_at(&tv_cal, tv_spot, tv_v0, &tv_spec, &tarf_cfg).unwrap();
    let grad = TapeScope::gradient_from(tv_rep.npv);
    let h_t = 1e-5;
    let checks = [
        (
            "spot",
            grad.gradient(tv_spot),
            (eval_tarf_f64(spot0 + h_t, v0_0, k_t, cap_t, ldn_t, rd0)
                - eval_tarf_f64(spot0 - h_t, v0_0, k_t, cap_t, ldn_t, rd0))
                / (2.0 * h_t),
        ),
        (
            "v0",
            grad.gradient(tv_v0),
            (eval_tarf_f64(spot0, v0_0 + h_t, k_t, cap_t, ldn_t, rd0)
                - eval_tarf_f64(spot0, v0_0 - h_t, k_t, cap_t, ldn_t, rd0))
                / (2.0 * h_t),
        ),
        (
            "strike",
            grad.gradient(tv_strike),
            (eval_tarf_f64(spot0, v0_0, k_t + h_t, cap_t, ldn_t, rd0)
                - eval_tarf_f64(spot0, v0_0, k_t - h_t, cap_t, ldn_t, rd0))
                / (2.0 * h_t),
        ),
        (
            "target_cap",
            grad.gradient(tv_cap),
            (eval_tarf_f64(spot0, v0_0, k_t, cap_t + h_t, ldn_t, rd0)
                - eval_tarf_f64(spot0, v0_0, k_t, cap_t - h_t, ldn_t, rd0))
                / (2.0 * h_t),
        ),
        (
            "downside_leverage",
            grad.gradient(tv_ldn),
            (eval_tarf_f64(spot0, v0_0, k_t, cap_t, ldn_t + h_t, rd0)
                - eval_tarf_f64(spot0, v0_0, k_t, cap_t, ldn_t - h_t, rd0))
                / (2.0 * h_t),
        ),
        (
            "r_dom",
            grad.gradient(tv_rd),
            (eval_tarf_f64(spot0, v0_0, k_t, cap_t, ldn_t, rd0 + h_t)
                - eval_tarf_f64(spot0, v0_0, k_t, cap_t, ldn_t, rd0 - h_t))
                / (2.0 * h_t),
        ),
    ];
    for (name, ad_g, fd_g) in checks {
        let tol = 5e-4 * (1.0 + fd_g.abs());
        assert!(
            (ad_g - fd_g).abs() < tol,
            "TapeVar 3D TARF Greek `{name}` mismatch: ad={ad_g}, fd={fd_g}"
        );
    }

    // Dual AD check on ZeroKnockout & FullCoupon modes with cap/floor/seasoning.
    for style in [
        TargetRedemptionStyle::FullCoupon,
        TargetRedemptionStyle::ZeroKnockout,
    ] {
        let eval_mode = |es: f64, k: f64, cap: f64| {
            let spec = FxSlvTarfSpec {
                notional: 1.0,
                strike: k,
                target_cap: cap,
                initial_accumulated_gain: 0.015,
                direction: FxTarfDirection::Bearish,
                upside_leverage: 1.2,
                downside_leverage: 1.8,
                fixing_cap: Some(0.06),
                fixing_floor: Some(-0.12),
                spot_barrier: None,
                fixing_times: vec![0.25, 0.50, 0.75],
                settlement_times: Vec::new(),
                redemption_style: style,
                smoothing_eps: 1e-3,
            };
            try_price_fx_slv_tarf_adi_at(&base_cal_f64, es, v0_0, &spec, &tarf_cfg)
                .unwrap()
                .npv
        };
        let d_spec = FxSlvTarfSpec {
            notional: Dual::<3>::one(),
            strike: Dual::<3>::variable(1.11, 1),
            target_cap: Dual::<3>::variable(0.09, 2),
            initial_accumulated_gain: Dual::<3>::from_f64(0.015),
            direction: FxTarfDirection::Bearish,
            upside_leverage: Dual::<3>::from_f64(1.2),
            downside_leverage: Dual::<3>::from_f64(1.8),
            fixing_cap: Some(Dual::<3>::from_f64(0.06)),
            fixing_floor: Some(Dual::<3>::from_f64(-0.12)),
            spot_barrier: None,
            fixing_times: vec![0.25, 0.50, 0.75],
            settlement_times: Vec::new(),
            redemption_style: style,
            smoothing_eps: 1e-3,
        };
        let d_res = try_price_fx_slv_tarf_adi_at(
            &d3_cal,
            Dual::<3>::variable(spot0, 0),
            Dual::<3>::from_f64(v0_0),
            &d_spec,
            &tarf_cfg,
        )
        .unwrap();
        let fd_s =
            (eval_mode(spot0 + h_t, 1.11, 0.09) - eval_mode(spot0 - h_t, 1.11, 0.09)) / (2.0 * h_t);
        let fd_k =
            (eval_mode(spot0, 1.11 + h_t, 0.09) - eval_mode(spot0, 1.11 - h_t, 0.09)) / (2.0 * h_t);
        let fd_c =
            (eval_mode(spot0, 1.11, 0.09 + h_t) - eval_mode(spot0, 1.11, 0.09 - h_t)) / (2.0 * h_t);
        assert!(
            (d_res.npv.d[0] - fd_s).abs() < 1e-5 * (1.0 + fd_s.abs()),
            "{style:?} Dual spot delta mismatch: ad={}, fd={fd_s}",
            d_res.npv.d[0]
        );
        assert!(
            (d_res.npv.d[1] - fd_k).abs() < 5e-4 * (1.0 + fd_k.abs()),
            "{style:?} Dual strike Greek mismatch: ad={}, fd={fd_k}",
            d_res.npv.d[1]
        );
        assert!(
            (d_res.npv.d[2] - fd_c).abs() < 5e-4 * (1.0 + fd_c.abs()),
            "{style:?} Dual target_cap Greek mismatch: ad={}, fd={fd_c}",
            d_res.npv.d[2]
        );
    }
}

#[test]
fn invalid_inputs_nan_lanes_and_tape_rollback_contracts() {
    let flat_lv = |_t: f64, _s: f64| Ok(0.15_f64);
    let p_ok = FxSlvHestonParams::<f64>::default();
    let cal_cfg = FxSlvAdiCalibrationConfig {
        nx: 21,
        nv: 11,
        nt: 8,
        ..Default::default()
    };

    // Domain validation checks on calibration.
    assert!(matches!(
        try_calibrate_fx_slv_adi(
            &FxSlvHestonParams { spot: 0.0, ..p_ok },
            1.0,
            &flat_lv,
            &cal_cfg
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_calibrate_fx_slv_adi(
            &FxSlvHestonParams { rho: 1.0, ..p_ok },
            1.0,
            &flat_lv,
            &cal_cfg
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_calibrate_fx_slv_adi(
            &FxSlvHestonParams {
                mixing_factor: 1.2,
                ..p_ok
            },
            1.0,
            &flat_lv,
            &cal_cfg
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_calibrate_fx_slv_adi(&p_ok, f64::NAN, &flat_lv, &cal_cfg),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    // Unrepresentable overflowing grid dimensions are rejected before allocation.
    assert!(matches!(
        try_calibrate_fx_slv_adi(
            &p_ok,
            1.0,
            &flat_lv,
            &FxSlvAdiCalibrationConfig {
                nx: usize::MAX,
                nv: 11,
                nt: 8,
                ..Default::default()
            }
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));

    // Non-finite Dual tangent lane rejection.
    let bad_dual = Dual::<1> {
        val: 1.10,
        d: [f64::NAN],
    };
    let flat_lv_d = |_t: f64, _s: Dual<1>| Ok(Dual::from_f64(0.15));
    assert!(matches!(
        try_calibrate_fx_slv_adi(
            &FxSlvHestonParams {
                spot: bad_dual,
                ..FxSlvHestonParams::<Dual<1>>::default()
            },
            1.0,
            &flat_lv_d,
            &cal_cfg
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));

    // Valid calibration followed by invalid vanilla & TARF queries.
    let cal = try_calibrate_fx_slv_adi(&p_ok, 1.0, &flat_lv, &cal_cfg).unwrap();
    assert!(matches!(
        try_price_fx_slv_vanilla_adi(&cal, -1.0, 1.0, true, &FxSlvVanillaAdiConfig::default()),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_fx_slv_vanilla_adi(&cal, 1.1, 1.5, true, &FxSlvVanillaAdiConfig::default()),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_fx_slv_tarf_adi(
            &cal,
            &FxSlvTarfSpec {
                fixing_times: vec![0.5, 0.5],
                ..Default::default()
            },
            &FxSlvTarfAdiConfig::default()
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_fx_slv_tarf_adi(
            &cal,
            &FxSlvTarfSpec {
                fixing_times: vec![0.5],
                settlement_times: vec![0.4],
                ..Default::default()
            },
            &FxSlvTarfAdiConfig::default()
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_fx_slv_tarf_adi(
            &cal,
            &FxSlvTarfSpec {
                fixing_floor: Some(0.05),
                ..Default::default()
            },
            &FxSlvTarfAdiConfig::default()
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_fx_slv_tarf_mc(
            &cal,
            &FxSlvTarfSpec::default(),
            &FxSlvMcConfig {
                n_paths: 0,
                ..Default::default()
            }
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_fx_slv_vanilla_mc(
            &cal,
            1.1,
            1.0,
            true,
            &FxSlvMcConfig {
                n_paths: 0,
                ..Default::default()
            }
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));

    // Verify TapeScope::rollback_on_err inside checked entry points preserves caller's live tape!
    let _guard = TapeScope::guard();
    let (x, spot_tv) = TapeScope::with_active(|t| (t.input(2.5), t.input(1.10)));
    let y = x * x + x * 3.0;
    let p_tv = FxSlvHestonParams {
        spot: spot_tv,
        ..FxSlvHestonParams::<TapeVar>::default()
    };
    let len_before = TapeScope::with_active(|t| t.len());

    // Trigger an error mid-calculation (closure fails after recording some tape ops).
    let failing_lv = |t: f64, s: TapeVar| -> Result<TapeVar, FxSlvAdiError> {
        let _tmp = s * s + TapeVar::from_f64(0.15);
        if t > 0.1 {
            return Err(FxSlvAdiError::InvalidInput("synthetic mid-solve failure"));
        }
        Ok(TapeVar::from_f64(0.15))
    };
    assert!(try_calibrate_fx_slv_adi(&p_tv, 1.0, &failing_lv, &cal_cfg).is_err());

    // Trigger direct errors across checked entry points with live TapeVar inputs.
    assert!(
        try_gatheral_dupire_local_vol(
            1.0,
            TapeVar::zero(),
            TapeVar::from_f64(-0.01),
            TapeVar::from_f64(0.02),
            TapeVar::zero(),
            TapeVar::zero(),
        )
        .is_err()
    );
    assert!(
        FxVannaVolgaDupireSurface::try_from_quotes(
            spot_tv,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            vec![(
                1.0,
                FxSmileQuote {
                    atm_vol: TapeVar::from_f64(-0.1),
                    rr_25d: TapeVar::zero(),
                    bf_25d: TapeVar::zero(),
                },
            )],
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "failed calibration and Dupire calls must rewind caller's AD tape cleanly"
    );
    let ok_lv_tv = |_t: f64, _s: TapeVar| Ok(TapeVar::from_f64(0.15));
    let cal_tv_valid = try_calibrate_fx_slv_adi(&p_tv, 1.0, &ok_lv_tv, &cal_cfg).unwrap();
    let len_after_valid = TapeScope::with_active(|t| t.len());
    assert!(
        try_price_fx_slv_tarf_adi_at(
            &cal_tv_valid,
            spot_tv,
            TapeVar::from_f64(0.01),
            &FxSlvTarfSpec {
                target_cap: TapeVar::from_f64(-0.05),
                ..Default::default()
            },
            &FxSlvTarfAdiConfig::default(),
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_after_valid,
        "failed 3D TARF ADI call must rewind caller's AD tape cleanly"
    );
    assert!(
        ql_fx::try_price_fx_slv_vanilla_adi_at(
            &cal_tv_valid,
            spot_tv,
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(-1.0),
            1.0,
            true,
            &FxSlvVanillaAdiConfig::default(),
        )
        .is_err()
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_after_valid,
        "failed vanilla ADI call must rewind caller's AD tape cleanly"
    );
    let g = TapeScope::gradient_from(y);
    assert!((g.gradient(x) - (2.0 * 2.5 + 3.0)).abs() < 1e-14);
}

#[test]
fn adversarial_fx_slv_and_3d_tarf_edge_regressions() {
    let flat_lv = |_t: f64, _s: f64| Ok(0.14);
    let p = FxSlvHestonParams {
        spot: 1.10,
        r_dom: 0.01,
        r_for: 0.15,
        v0: 0.025,
        kappa: 1.5,
        theta: 0.025,
        vol_of_vol: 0.35,
        rho: -0.4,
        mixing_factor: 0.8,
    };

    // 1. Checked usize overflow on rannacher_steps = usize::MAX returns Err (no panic/wrap).
    assert!(
        try_calibrate_fx_slv_adi(
            &p,
            1.0,
            &flat_lv,
            &FxSlvAdiCalibrationConfig {
                rannacher_steps: usize::MAX,
                ..Default::default()
            },
        )
        .is_err()
    );
    let cal_neg_carry = try_calibrate_fx_slv_adi(
        &p,
        1.0,
        &flat_lv,
        &FxSlvAdiCalibrationConfig {
            nx: 41,
            nv: 21,
            nt: 20,
            rannacher_steps: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        try_price_fx_slv_tarf_adi(
            &cal_neg_carry,
            &FxSlvTarfSpec::default(),
            &FxSlvTarfAdiConfig {
                rannacher_steps: usize::MAX,
                ..Default::default()
            },
        )
        .is_err()
    );

    // 2. Unvalidated public FxSlvAdiCalibration fields (empty grids, NaN expiry) return Err.
    let mut bad_cal = cal_neg_carry.clone();
    bad_cal.expiry = f64::NAN;
    assert!(
        try_price_fx_slv_vanilla_adi(&bad_cal, 1.10, 0.5, true, &FxSlvVanillaAdiConfig::default())
            .is_err()
    );
    assert!(
        try_price_fx_slv_vanilla_mc(&bad_cal, 1.10, 0.5, true, &FxSlvMcConfig::default()).is_err()
    );
    let mut bad_cal2 = cal_neg_carry.clone();
    bad_cal2.log_spot_grid.clear();
    assert!(
        try_price_fx_slv_tarf_adi(
            &bad_cal2,
            &FxSlvTarfSpec::default(),
            &FxSlvTarfAdiConfig::default()
        )
        .is_err()
    );
    assert!(
        try_price_fx_slv_tarf_mc(
            &bad_cal2,
            &FxSlvTarfSpec::default(),
            &FxSlvMcConfig::default()
        )
        .is_err()
    );

    // 3. Large negative carry (r_for = 0.15 >> r_dom = 0.01) on dense nx=95 stays finite (no Thomas zero-pivot).
    let tarf_neg = try_price_fx_slv_tarf_adi(
        &cal_neg_carry,
        &FxSlvTarfSpec {
            strike: 1.05,
            target_cap: 0.10,
            fixing_times: vec![0.25, 0.50, 0.75, 1.0],
            ..Default::default()
        },
        &FxSlvTarfAdiConfig {
            nx: 95,
            nv: 15,
            na: 15,
            steps_per_fixing: 4,
            rannacher_steps: 0,
        },
    )
    .unwrap();
    assert!(tarf_neg.npv.is_finite() && tarf_neg.delta.is_finite());

    // 4. Smoothed 3D TARF jump (smoothing_eps > r_a) does NOT falsely knock out deep downside!
    let deep_down_spec = FxSlvTarfSpec {
        notional: 1.0,
        strike: 1.50,
        target_cap: 0.08,
        initial_accumulated_gain: 0.0792, // r_a = 0.0008 < smoothing_eps = 0.005
        direction: FxTarfDirection::Bullish,
        upside_leverage: 1.0,
        downside_leverage: 2.0,
        fixing_cap: None,
        fixing_floor: None,
        spot_barrier: None,
        fixing_times: vec![0.25],
        settlement_times: vec![0.25],
        redemption_style: TargetRedemptionStyle::ExactCap,
        smoothing_eps: 0.0,
    };
    let mut smooth_down = deep_down_spec.clone();
    smooth_down.smoothing_eps = 0.005;
    let t_cfg = FxSlvTarfAdiConfig {
        nx: 41,
        nv: 13,
        na: 21,
        steps_per_fixing: 6,
        rannacher_steps: 2,
    };
    let npv_sharp = try_price_fx_slv_tarf_adi(&cal_neg_carry, &deep_down_spec, &t_cfg)
        .unwrap()
        .npv;
    let npv_smooth = try_price_fx_slv_tarf_adi(&cal_neg_carry, &smooth_down, &t_cfg)
        .unwrap()
        .npv;
    assert!(
        (npv_smooth - npv_sharp).abs() < 1e-3,
        "smoothed TARF falsely knocked out deep downside: sharp={npv_sharp}, smooth={npv_smooth}"
    );

    // 5. Continuity & primal invariance as mixing_factor -> 0+ with non-flat wing Dupire smile.
    let smile_lv = |_t: f64, s: f64| Ok(0.14 + 0.25 * (s / 1.10).ln().powi(2));
    let p_lv = FxSlvHestonParams {
        spot: 1.10,
        r_dom: 0.03,
        r_for: 0.01,
        v0: 0.02,
        kappa: 1.5,
        theta: 0.02,
        vol_of_vol: 0.30,
        rho: -0.4,
        mixing_factor: 0.0,
    };
    let c_cfg = FxSlvAdiCalibrationConfig {
        nx: 41,
        nv: 19,
        nt: 16,
        ..Default::default()
    };
    let cal_0 = try_calibrate_fx_slv_adi(&p_lv, 0.5, &smile_lv, &c_cfg).unwrap();
    let cal_eps = try_calibrate_fx_slv_adi(
        &FxSlvHestonParams {
            mixing_factor: 1e-6,
            ..p_lv
        },
        0.5,
        &smile_lv,
        &c_cfg,
    )
    .unwrap();
    let max_lev_diff = cal_0
        .leverage_slices
        .last()
        .unwrap()
        .iter()
        .zip(cal_eps.leverage_slices.last().unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_lev_diff < 5e-3,
        "mixing_factor -> 0+ wing leverage discontinuity: max_lev_diff={max_lev_diff}"
    );

    // 6. Live AD sensitivity of Feller-violated calibration wrt vol_of_vol & A0 = 0+ PCHIP AD.
    let feller_d = FxSlvHestonParams {
        spot: Dual::<1>::from_value(1.10),
        r_dom: Dual::from_value(0.03),
        r_for: Dual::from_value(0.01),
        v0: Dual::from_value(0.02),
        kappa: Dual::from_value(1.0),
        theta: Dual::from_value(0.015),
        vol_of_vol: Dual::<1>::variable(0.55, 0),
        rho: Dual::from_value(-0.5),
        mixing_factor: Dual::from_value(1.0),
    };
    let flat_d = |_t: f64, _s: Dual<1>| Ok(Dual::from_value(0.14));
    let cal_d = try_calibrate_fx_slv_adi(&feller_d, 0.5, &flat_d, &c_cfg).unwrap();
    let h = 1e-4;
    let cal_up = try_calibrate_fx_slv_adi(
        &FxSlvHestonParams {
            spot: 1.10,
            r_dom: 0.03,
            r_for: 0.01,
            v0: 0.02,
            kappa: 1.0,
            theta: 0.015,
            vol_of_vol: 0.55 + h,
            rho: -0.5,
            mixing_factor: 1.0,
        },
        0.5,
        &flat_lv,
        &c_cfg,
    )
    .unwrap();
    let cal_dn = try_calibrate_fx_slv_adi(
        &FxSlvHestonParams {
            spot: 1.10,
            r_dom: 0.03,
            r_for: 0.01,
            v0: 0.02,
            kappa: 1.0,
            theta: 0.015,
            vol_of_vol: 0.55 - h,
            rho: -0.5,
            mixing_factor: 1.0,
        },
        0.5,
        &flat_lv,
        &c_cfg,
    )
    .unwrap();
    let mid_i = cal_d.spot_grid.len() / 2;
    let d_lev_ad = cal_d.leverage_slices.last().unwrap()[mid_i].d[0];
    let d_lev_fd = (cal_up.leverage_slices.last().unwrap()[mid_i]
        - cal_dn.leverage_slices.last().unwrap()[mid_i])
        / (2.0 * h);
    assert!(
        (d_lev_ad - d_lev_fd).abs() < 2e-2 * d_lev_fd.abs().max(1.0),
        "Feller-violated dz[0] AD mismatch: ad={d_lev_ad}, fd={d_lev_fd}"
    );

    // A0 = Dual::variable(0.0, 0) preserves right-hand d(NPV)/dA0 != 0.
    let cal_d_base = try_calibrate_fx_slv_adi(
        &FxSlvHestonParams {
            spot: Dual::<1>::from_value(1.10),
            r_dom: Dual::from_value(0.03),
            r_for: Dual::from_value(0.01),
            v0: Dual::from_value(0.02),
            kappa: Dual::from_value(1.5),
            theta: Dual::from_value(0.02),
            vol_of_vol: Dual::from_value(0.30),
            rho: Dual::from_value(-0.4),
            mixing_factor: Dual::from_value(0.8),
        },
        0.5,
        &flat_d,
        &c_cfg,
    )
    .unwrap();
    let tarf_a0 = try_price_fx_slv_tarf_adi(
        &cal_d_base,
        &FxSlvTarfSpec {
            notional: Dual::from_value(1.0),
            strike: Dual::from_value(1.10),
            target_cap: Dual::from_value(0.08),
            initial_accumulated_gain: Dual::<1>::variable(0.0, 0),
            direction: FxTarfDirection::Bullish,
            upside_leverage: Dual::from_value(1.0),
            downside_leverage: Dual::from_value(2.0),
            fixing_cap: None,
            fixing_floor: None,
            spot_barrier: None,
            fixing_times: vec![0.25, 0.50],
            settlement_times: vec![0.25, 0.50],
            redemption_style: TargetRedemptionStyle::ExactCap,
            smoothing_eps: 0.0,
        },
        &t_cfg,
    )
    .unwrap();
    assert!(
        tarf_a0.npv.d[0].is_finite() && tarf_a0.npv.d[0].abs() > 1e-3,
        "A0 = 0+ PCHIP AD tangent dropped: {}",
        tarf_a0.npv.d[0]
    );

    // 7. FxVannaVolgaDupireSurface::try_from_smile rejects non-positive / NaN expiry.
    let mut bad_smile = FxVannaVolgaSmile::new(
        1.10,
        0.03,
        0.01,
        1.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: -0.01,
            bf_25d: 0.004,
        },
    );
    bad_smile.expiry = -0.5;
    assert!(FxVannaVolgaDupireSurface::try_from_smile(bad_smile).is_err());
    bad_smile.expiry = f64::NAN;
    assert!(FxVannaVolgaDupireSurface::try_from_smile(bad_smile).is_err());
}

#[test]
fn slv_tarf_mc_redeems_repeated_capped_gains_at_the_tenth_fixing() {
    let cal = try_calibrate_fx_slv_adi(
        &FxSlvHestonParams::default(),
        1.,
        &|_: f64, _: f64| Ok(0.1),
        &FxSlvAdiCalibrationConfig {
            nx: 31,
            nv: 17,
            nt: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let cfg = FxSlvMcConfig {
        n_paths: 4,
        steps_per_year: 36,
        seed: 42,
    };
    for (style, cash) in [
        (TargetRedemptionStyle::ExactCap, 1.),
        (TargetRedemptionStyle::FullCoupon, 1.),
        (TargetRedemptionStyle::ZeroKnockout, 0.9),
    ] {
        let s = FxSlvTarfSpec {
            strike: 0.01,
            target_cap: 1.,
            fixing_cap: Some(0.1),
            fixing_times: (1..=11).map(|i| f64::from(i) / 12.).collect(),
            redemption_style: style,
            ..Default::default()
        };
        let out = try_price_fx_slv_tarf_mc(&cal, &s, &cfg).unwrap();
        assert_eq!(out.target_knockout_probability, 1.);
        assert_eq!(out.expected_knockout_time, 10. / 12.);
        assert!((out.expected_accumulated_gain - cash).abs() < 1e-14);
        for (target_cap, time) in [
            (0.7_f64.next_down(), 1.),
            (0.7, 1.),
            (0.7_f64.next_up(), 2.),
        ] {
            let short = FxSlvTarfSpec {
                initial_accumulated_gain: 0.2,
                fixing_cap: Some(0.5),
                target_cap,
                ..s.clone()
            };
            let out = try_price_fx_slv_tarf_mc(&cal, &short, &cfg).unwrap();
            assert_eq!(out.expected_knockout_time, time / 12.);
        }
    }
}

#[test]
fn seasoned_near_cap_tarf_left_limit_matches_mc_and_step_cap_guard() {
    let flat_lv = |_t: f64, _s: f64| Ok(0.14);
    let p = FxSlvHestonParams {
        spot: 1.10,
        r_dom: 0.03,
        r_for: 0.01,
        v0: 0.02,
        kappa: 1.5,
        theta: 0.02,
        vol_of_vol: 0.30,
        rho: -0.4,
        mixing_factor: 0.8,
    };
    let cal = try_calibrate_fx_slv_adi(
        &p,
        1.0,
        &flat_lv,
        &FxSlvAdiCalibrationConfig {
            nx: 51,
            nv: 21,
            nt: 24,
            ..Default::default()
        },
    )
    .unwrap();

    let adi_cfg = FxSlvTarfAdiConfig {
        nx: 61,
        nv: 17,
        na: 17, // last alive cell is [15/16 = 0.9375, 1.0)
        steps_per_fixing: 8,
        rannacher_steps: 2,
    };
    let mc_cfg = FxSlvMcConfig {
        n_paths: 40_000,
        steps_per_year: 100,
        seed: 0x2026_7A2F,
    };

    // Seasoned near-cap TARFs with u_init = 0.078 / 0.08 = 0.975 in [(na-2)/(na-1), 1):
    // OTM fixings pay -loss and survive on slice na-1; ITM fixings knock out paying ExactCap/FullCoupon.
    for (label, strike, style) in [
        (
            "ExactCap_OTM_downside",
            1.12,
            TargetRedemptionStyle::ExactCap,
        ),
        (
            "FullCoupon_ITM_uncapped",
            1.08,
            TargetRedemptionStyle::FullCoupon,
        ),
    ] {
        let spec = FxSlvTarfSpec {
            notional: 1.0,
            strike,
            target_cap: 0.08,
            initial_accumulated_gain: 0.078,
            direction: FxTarfDirection::Bullish,
            upside_leverage: 1.0,
            downside_leverage: 2.0,
            fixing_cap: None,
            fixing_floor: None,
            spot_barrier: None,
            fixing_times: vec![0.25, 0.50, 0.75, 1.00],
            settlement_times: vec![0.25, 0.50, 0.75, 1.00],
            redemption_style: style,
            smoothing_eps: 0.0,
        };
        let adi = try_price_fx_slv_tarf_adi(&cal, &spec, &adi_cfg).unwrap();
        let mc = try_price_fx_slv_tarf_mc(&cal, &spec, &mc_cfg).unwrap();
        let diff = (adi.npv - mc.npv).abs();
        let tol = 4.0 * mc.std_error + 2.5e-3;
        assert!(
            diff <= tol,
            "{label}: near-cap TARF ADI={:.6} vs MC={:.6} (se={:.6}, diff={diff:.6}, tol={tol:.6})",
            adi.npv,
            mc.npv,
            mc.std_error
        );
    }

    // LOW-5: Total substep cap accounts for fixing_times.len() * (steps_per_fixing + rannacher_steps).
    let many_fixings = FxSlvTarfSpec {
        fixing_times: (1..=2_000).map(|k| k as f64 / 2_000.0).collect(),
        ..Default::default()
    };
    assert!(
        try_price_fx_slv_tarf_adi(
            &cal,
            &many_fixings,
            &FxSlvTarfAdiConfig {
                nx: 21,
                nv: 9,
                na: 5,
                steps_per_fixing: 60,
                rannacher_steps: 2,
            },
        )
        .is_err()
    );
}

#[test]
fn qe_mc_small_and_zero_mixed_xi_martingale_and_price_stability() {
    let spot = 1.10;
    let r_dom = 0.03;
    let r_for = 0.01;
    let expiry = 1.0;
    let strike = 1.12;
    let v0 = 0.09;
    let theta = 0.04;
    let kappa = 2.0;
    let avg_var = theta + (v0 - theta) * (1.0 - (-kappa * expiry).exp()) / (kappa * expiry);
    let sigma_det = avg_var.sqrt();
    let fwd = spot * ((r_dom - r_for) * expiry).exp();
    let df_d = (-r_dom * expiry).exp();
    let d1 = ((fwd / strike).ln() + 0.5 * avg_var * expiry) / (sigma_det * expiry.sqrt());
    let d2 = d1 - sigma_det * expiry.sqrt();
    let exact_bs = df_d * (fwd * Real::norm_cdf(d1) - strike * Real::norm_cdf(d2));

    let cal_cfg = FxSlvAdiCalibrationConfig {
        nx: 41,
        nv: 11,
        nt: 20,
        ..Default::default()
    };
    let mc_cfg = FxSlvMcConfig {
        n_paths: 8_192,
        steps_per_year: 50,
        seed: 2026_0991,
    };
    // Match the exact local vol sqrt(v_det(t)) so unit-leverage L(t,S) == 1 across all tiny mixed_xi.
    let det_lv = |t: f64, _s: f64| -> Result<f64, FxSlvAdiError> {
        Ok((theta + (v0 - theta) * (-kappa * t).exp()).sqrt())
    };
    for rho in [-0.7, 0.7] {
        for mixed_xi in [0.0, 1e-11, 1e-8, 1e-6, 1e-5] {
            let params = FxSlvHestonParams {
                spot,
                r_dom,
                r_for,
                v0,
                kappa,
                theta,
                vol_of_vol: mixed_xi,
                rho,
                mixing_factor: 1.0,
            };
            let cal = try_calibrate_fx_slv_adi(&params, expiry, &det_lv, &cal_cfg).unwrap();
            let mc = try_price_fx_slv_vanilla_mc(&cal, strike, expiry, true, &mc_cfg).unwrap();
            assert!(
                mc.price.is_finite() && mc.std_error.is_finite(),
                "non-finite MC output for rho={rho}, mixed_xi={mixed_xi:e}"
            );
            assert!(
                (mc.price - exact_bs).abs() < 4.5 * mc.std_error + 1.5e-3,
                "QE MC drift/vol blow-up at rho={rho}, mixed_xi={mixed_xi:e}: mc={:.6} vs exact_bs={exact_bs:.6} (se={:.6})",
                mc.price,
                mc.std_error
            );
        }
    }

    // High-psi (psi > 1.5) QE exponential-tail branch: verify finite martingale / parity across both rho signs.
    let hi_lv = |_t: f64, _s: f64| -> Result<f64, FxSlvAdiError> { Ok(0.10) };
    let hi_cal_cfg = FxSlvAdiCalibrationConfig {
        nx: 41,
        nv: 15,
        nt: 20,
        ..Default::default()
    };
    let hi_mc_cfg = FxSlvMcConfig {
        n_paths: 8_192,
        steps_per_year: 40,
        seed: 2026_0993,
    };
    for rho in [-0.7, 0.7] {
        let params = FxSlvHestonParams {
            spot,
            r_dom,
            r_for,
            v0: 0.01,
            kappa: 1.5,
            theta: 0.01,
            vol_of_vol: 1.8, // high vol-of-vol -> large psi > 1.5
            rho,
            mixing_factor: 1.0,
        };
        let cal = try_calibrate_fx_slv_adi(&params, 0.5, &hi_lv, &hi_cal_cfg).unwrap();
        let mc_c = try_price_fx_slv_vanilla_mc(&cal, strike, 0.5, true, &hi_mc_cfg).unwrap();
        let mc_p = try_price_fx_slv_vanilla_mc(&cal, strike, 0.5, false, &hi_mc_cfg).unwrap();
        let fwd_h = spot * ((r_dom - r_for) * 0.5).exp();
        let df_h = (-r_dom * 0.5).exp();
        let parity = (mc_c.price - mc_p.price) - df_h * (fwd_h - strike);
        assert!(
            mc_c.price.is_finite()
                && mc_p.price.is_finite()
                && parity.abs() < 4.5 * (mc_c.std_error + mc_p.std_error) + 2e-3,
            "high-psi QE put-call parity / martingale drift at rho={rho}: c={:.6}, p={:.6}, parity={parity:.6}",
            mc_c.price,
            mc_p.price
        );
    }
}

#[test]
fn slv_mc_weights_each_path_once_for_vanilla_and_tarf() {
    let p = FxSlvHestonParams {
        spot: 1.,
        r_dom: 0.,
        r_for: 0.,
        rho: 0.,
        mixing_factor: 0.,
        ..Default::default()
    };
    let mut cal = try_calibrate_fx_slv_adi(
        &p,
        1.,
        &|_: f64, _: f64| Ok(0.1),
        &FxSlvAdiCalibrationConfig {
            nx: 31,
            nv: 17,
            nt: 16,
            ..Default::default()
        },
    )
    .unwrap();
    for row in &mut cal.leverage_slices {
        row.fill(1.);
    }
    let cfg = FxSlvMcConfig {
        n_paths: 5,
        steps_per_year: 4,
        seed: 42,
    };
    let rng = ql_mc::PhiloxRng::new(cfg.seed);
    let gains: [f64; 5] = std::array::from_fn(|i| {
        let z = (0..4)
            .map(|m| rng.normal4((i / 2) as u64, m)[1])
            .sum::<f64>()
            / 2.;
        let w = if i % 2 == 0 { z } else { -z };
        ((0.1 * w - 0.005).exp() - 1.).max(0.)
    });
    let mc = try_price_fx_slv_vanilla_mc(&cal, 1., 1., true, &cfg).unwrap();
    let [a, b, c, d, _] = gains;
    let pair_var = ((a + b) - (c + d)).powi(2) / 8.;
    let diff_sq = ((a - b).powi(2) + (c - d).powi(2)) / 8.;
    assert!((mc.price - gains.iter().sum::<f64>() / 5.).abs() < 1e-14);
    assert!((mc.std_error - (9. * pair_var + diff_sq).sqrt() / 5.).abs() < 1e-14);
    let spec = FxSlvTarfSpec {
        strike: 1.,
        target_cap: 0.01,
        fixing_times: vec![1.],
        redemption_style: TargetRedemptionStyle::FullCoupon,
        downside_leverage: 0.,
        ..Default::default()
    };
    let tarf = try_price_fx_slv_tarf_mc(&cal, &spec, &cfg).unwrap();
    let ko_count = gains.iter().filter(|&&x| x >= spec.target_cap).count();
    assert!((tarf.npv - mc.price).abs() < 1e-14);
    assert!((tarf.expected_accumulated_gain - mc.price).abs() < 1e-14);
    assert!((tarf.std_error - mc.std_error).abs() < 1e-14);
    assert_eq!(tarf.target_knockout_probability, ko_count as f64 / 5.);
}

#[test]
fn slv_mc_rejects_excessive_steps_and_overflow_before_simulation() {
    let cal = try_calibrate_fx_slv_adi(
        &FxSlvHestonParams::default(),
        1.,
        &|_: f64, _: f64| Ok(0.1),
        &FxSlvAdiCalibrationConfig {
            nx: 31,
            nv: 17,
            nt: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let spec = FxSlvTarfSpec::default();
    for (n_paths, steps_per_year) in [(1, usize::MAX), (usize::MAX, 4), (1, 100_001)] {
        let cfg = FxSlvMcConfig {
            n_paths,
            steps_per_year,
            seed: 42,
        };
        assert!(matches!(
            try_price_fx_slv_vanilla_mc(&cal, 1., 1., true, &cfg),
            Err(FxSlvAdiError::InvalidInput(_))
        ));
        assert!(matches!(
            try_price_fx_slv_tarf_mc(&cal, &spec, &cfg),
            Err(FxSlvAdiError::InvalidInput(_))
        ));
        assert_eq!(
            try_price_fx_slv_vanilla_mc(&cal, 1., 0., true, &cfg)
                .unwrap()
                .std_error,
            0.
        );
        let settled = FxSlvTarfSpec {
            initial_accumulated_gain: spec.target_cap,
            ..spec.clone()
        };
        assert_eq!(
            try_price_fx_slv_tarf_mc(&cal, &settled, &cfg).unwrap().npv,
            0.
        );
    }
    let spec = FxSlvTarfSpec {
        fixing_times: vec![1e-8, 1.],
        ..spec
    };
    let cfg = FxSlvMcConfig {
        n_paths: 1,
        steps_per_year: 99_999,
        seed: 42,
    };
    assert!(matches!(
        try_price_fx_slv_tarf_mc(&cal, &spec, &cfg),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
}

fn small_adi_calibration() -> FxSlvAdiCalibrationConfig {
    FxSlvAdiCalibrationConfig {
        nx: 31,
        nv: 17,
        nt: 12,
        ..Default::default()
    }
}

#[test]
fn explicit_dupire_uses_supplied_derivatives_without_quote_regularization() {
    let vol = |w, dt, dyy| try_gatheral_dupire_local_vol(1., 0., w, dt, 0., dyy);
    // Flat in strike, so local variance is exactly the calendar derivative.
    for (w, dt) in [(0.01, 0.0001), (1e-12, 1e-12), (1e-310, 1e-310)] {
        assert!((vol(w, dt, 0.).unwrap() / f64::sqrt(dt) - 1.).abs() < 1e-14);
    }
    assert_eq!(vol(0.1, 0., 0.).unwrap(), 0.);
    assert!(vol(0.1, -0.01, 0.).is_err());
    assert!(vol(0.1, 0.04, -2.).is_err());
    // Positive density g(0) = 1 + w''(0)/2 = .01 is still admissible.
    assert!((vol(0.1, 0.04, -1.98).unwrap() - 2.).abs() < 2e-14);
    let d = Dual::<1>::from_value;
    let active =
        |s| try_gatheral_dupire_local_vol(1., d(0.), d(0.01), Dual::variable(s, 0), d(0.), d(0.));
    assert!((active(1e-4).unwrap().d[0] - 50.).abs() < 1e-12);
    assert!(active(0.).is_err());
}

#[test]
fn dupire_log_moneyness_queries_validate_the_market_and_restore_the_tape() {
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1.));
    let before = x * x;
    let c = TapeVar::from_f64;
    let mut surface = FxVannaVolgaDupireSurface::try_from_flat_quote(
        x,
        c(0.03),
        c(0.01),
        FxSmileQuote {
            atm_vol: c(0.1),
            rr_25d: c(0.),
            bf_25d: c(0.),
        },
    )
    .unwrap();
    let mark = TapeScope::with_active(|t| t.len());
    for (t, y) in [(f64::NAN, 0.), (-1., 0.), (1., f64::INFINITY)] {
        assert!(surface.implied_vol_at_log_moneyness(t, c(y)).is_err());
    }
    surface.r_dom = c(1000.);
    assert!(surface.implied_vol_at_log_moneyness(1., c(0.)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    assert_eq!(TapeScope::gradient_from(before).gradient(x), 2.);
}

#[test]
fn slv_checks_every_local_volatility_sample_and_its_active_lanes() {
    let cfg = small_adi_calibration();
    for mixing_factor in [0., 1.] {
        let p = FxSlvHestonParams {
            mixing_factor,
            ..Default::default()
        };
        for bad in [0., -0.1, f64::INFINITY, f64::NAN] {
            let lv = |t: f64, _| Ok(if t > 0.1 { bad } else { 0.12 });
            assert!(matches!(
                try_calibrate_fx_slv_adi(&p, 1., &lv, &cfg),
                Err(FxSlvAdiError::InvalidInput(_))
            ));
        }
    }
    let p = FxSlvHestonParams::<Dual<1>>::default();
    let bad_lane = |t: f64, _| {
        Ok(Dual {
            val: 0.11,
            d: [if t > 0.2 { f64::NAN } else { 0. }],
        })
    };
    assert!(matches!(
        try_calibrate_fx_slv_adi(&p, 1., &bad_lane, &cfg),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.12));
    let mark = TapeScope::with_active(|t| t.len());
    let p = FxSlvHestonParams::<TapeVar>::default();
    let lv = |t: f64, _| Ok(if t > 0.1 { -x } else { x });
    assert!(try_calibrate_fx_slv_adi(&p, 1., &lv, &cfg).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
}

#[test]
fn slv_calibration_does_not_drop_short_expiries_or_overflow_the_time_grid() {
    let p = FxSlvHestonParams {
        mixing_factor: 0.,
        ..Default::default()
    };
    let lv = |_, _| Ok(0.1);
    let cfg = small_adi_calibration();
    let cal = try_calibrate_fx_slv_adi(&p, 1e-13, &lv, &cfg).unwrap();
    assert_eq!(cal.times.last(), Some(&cal.expiry));
    assert!(cal.times.windows(2).all(|t| t[0] < t[1]));
    assert_eq!(cal.leverage_slices.len(), cal.times.len());
    assert!(
        try_calibrate_fx_slv_adi(&p, 1., &lv, &FxSlvAdiCalibrationConfig { nt: 2000, ..cfg })
            .is_ok()
    );
    let mut malformed = cal;
    malformed.expiry = 0.25;
    assert!(
        try_price_fx_slv_vanilla_adi(
            &malformed,
            p.spot,
            0.1,
            true,
            &FxSlvVanillaAdiConfig::default()
        )
        .is_err()
    );
}

#[test]
fn unrepresentable_adi_iteration_counts_return_typed_errors() {
    let cfg = small_adi_calibration();
    let p = FxSlvHestonParams::<f64>::default();
    let lv = |_, _| Ok(0.1);
    assert!(matches!(
        try_calibrate_fx_slv_adi(
            &p,
            1.,
            &lv,
            &FxSlvAdiCalibrationConfig {
                predictor_corrector_steps: usize::MAX,
                ..cfg
            }
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
    let cal = try_calibrate_fx_slv_adi(&p, 1., &lv, &cfg).unwrap();
    assert!(matches!(
        try_price_fx_slv_vanilla_adi(
            &cal,
            1.,
            1.,
            true,
            &FxSlvVanillaAdiConfig {
                nt: usize::MAX,
                ..Default::default()
            }
        ),
        Err(FxSlvAdiError::InvalidInput(_))
    ));
}

#[test]
fn normalized_fx_units_preserve_leverage_prices_greeks_and_continuous_barriers() {
    let solve = |unit: f64| {
        let p = FxSlvHestonParams {
            spot: unit,
            r_dom: 0.,
            r_for: 0.,
            mixing_factor: 0.,
            ..Default::default()
        };
        let lv = |_: f64, s: f64| Ok(0.1 + 0.2 * (s / unit).ln().powi(2));
        let cal = try_calibrate_fx_slv_adi(&p, 1., &lv, &small_adi_calibration()).unwrap();
        let van = try_price_fx_slv_vanilla_adi(
            &cal,
            unit,
            1.,
            true,
            &FxSlvVanillaAdiConfig {
                nx: 65,
                nv: 13,
                nt: 30,
            },
        )
        .unwrap();
        let tarf = FxSlvTarfSpec {
            strike: 0.75 * unit,
            target_cap: 0.1 * unit,
            fixing_times: vec![0.125],
            spot_barrier: Some(FxTarfSpotBarrier {
                level: 1.6 * unit,
                is_up_and_out: true,
                monitoring: FxTarfBarrierMonitoring::Continuous,
            }),
            ..Default::default()
        };
        let adi = try_price_fx_slv_tarf_adi(
            &cal,
            &tarf,
            &FxSlvTarfAdiConfig {
                nx: 65,
                nv: 13,
                na: 9,
                steps_per_fixing: 10,
                rannacher_steps: 2,
            },
        )
        .unwrap();
        let mc = try_price_fx_slv_tarf_mc(
            &cal,
            &tarf,
            &FxSlvMcConfig {
                n_paths: 500,
                steps_per_year: 40,
                seed: 42,
            },
        )
        .unwrap();
        assert_eq!(mc.barrier_knockout_probability, 0.);
        [
            cal.leverage(0.25, unit),
            cal.leverage_real(0.25, unit),
            van.price / unit,
            van.delta,
            van.gamma * unit,
            adi.npv / unit,
            mc.npv / unit,
        ]
    };
    let reference = solve(1.);
    assert!((reference[0] - 1.).abs() < 1e-12);
    assert!((reference[5] - 0.1).abs() < 2e-6);
    for unit in [1e-170, 1e-16, 1e170] {
        for (scaled, expected) in solve(unit).into_iter().zip(reference) {
            assert!(
                (scaled - expected).abs() < 2e-10,
                "unit={unit:e} observed={scaled} expected={expected}"
            );
        }
    }
}

#[test]
fn narrow_fx_laws_resolve_call_premiums_in_both_pde_directions() {
    for mixing_factor in [0., 1.] {
        let p = FxSlvHestonParams {
            spot: 1.,
            r_dom: 0.,
            r_for: 0.,
            rho: -0.5,
            vol_of_vol: 0.2,
            mixing_factor,
            ..Default::default()
        };
        for (sigma, t) in [(1e-4, 1.), (1e-8, 1.), (0.1, 1e-10)] {
            let cc = FxSlvAdiCalibrationConfig {
                nx: 65,
                nv: 21,
                nt: 30,
                ..Default::default()
            };
            let cal = try_calibrate_fx_slv_adi(&p, t, &|_, _| Ok(sigma), &cc).unwrap();
            let price = try_price_fx_slv_vanilla_adi(
                &cal,
                1.,
                t,
                true,
                &FxSlvVanillaAdiConfig {
                    nx: 65,
                    nv: 21,
                    nt: 30,
                },
            )
            .unwrap();
            let expected = garman_kohlhagen_price(1., 1., sigma, t, 0., 0., true);
            let density_call = cal
                .spot_grid
                .iter()
                .zip(&cal.marginal_log_spot_density)
                .zip(&cal.dx)
                .map(|((&s, &q), &dx)| (s - 1.).max(0.) * q * dx)
                .sum::<f64>();
            assert!((cal.leverage(0., 1.) * p.v0.sqrt() / sigma - 1.).abs() < 1e-12);
            assert!(
                (price.price / expected - 1.).abs() < 0.004,
                "backward={price:?} expected={expected}"
            );
            assert!(
                (density_call / expected - 1.).abs() < 0.004,
                "forward={density_call} expected={expected}"
            );
        }
    }
}

#[test]
fn forward_level_pde_preserves_fx_parity_with_carry_larger_than_total_volatility() {
    for carry in [-0.08, 0.15] {
        let p = FxSlvHestonParams {
            spot: 1.,
            r_dom: 0.03,
            r_for: 0.03 - carry,
            mixing_factor: 0.,
            ..Default::default()
        };
        let cal =
            try_calibrate_fx_slv_adi(&p, 1., &|_, _| Ok(0.02), &small_adi_calibration()).unwrap();
        let k = carry.exp();
        let cfg = FxSlvVanillaAdiConfig {
            nx: 51,
            nv: 19,
            nt: 30,
        };
        let call = try_price_fx_slv_vanilla_adi(&cal, k, 1., true, &cfg).unwrap();
        let put = try_price_fx_slv_vanilla_adi(&cal, k, 1., false, &cfg).unwrap();
        let expected = garman_kohlhagen_price(p.spot, k, 0.02, 1., p.r_dom, p.r_for, true);
        assert!(
            (call.price - expected).abs() < 2e-5,
            "actual={} expected={expected}",
            call.price
        );
        assert!((call.price - put.price).abs() < 1e-12);
        assert!((call.delta - put.delta - (-p.r_for).exp()).abs() < 2e-11);
        assert!((call.gamma - put.gamma).abs() < 2e-9);
        let expired = try_price_fx_slv_vanilla_adi(&cal, 1., 0., true, &cfg).unwrap();
        assert_eq!(
            [expired.price, expired.delta, expired.gamma, expired.dv0],
            [0.; 4]
        );
    }
}

#[test]
fn low_feller_fx_slv_converges_towards_flat_local_vol_and_preserves_mass() {
    let p = FxSlvHestonParams {
        spot: 1.,
        r_dom: 0.03,
        r_for: 0.01,
        kappa: 1.,
        theta: 0.01,
        v0: 0.01,
        rho: -0.85,
        vol_of_vol: 1.,
        mixing_factor: 1.,
    };
    let exact = garman_kohlhagen_price(1., 1., 0.2, 5., p.r_dom, p.r_for, true);
    let price = |nx, nv, nt, vc: FxSlvVanillaAdiConfig| {
        let cal = try_calibrate_fx_slv_adi(
            &p,
            5.,
            &|_, _| Ok(0.2),
            &FxSlvAdiCalibrationConfig {
                nx,
                nv,
                nt,
                ..Default::default()
            },
        )
        .unwrap();
        let mean = cal
            .spot_grid
            .iter()
            .zip(&cal.marginal_log_spot_density)
            .zip(&cal.dx)
            .map(|((&s, &q), &dx)| s * q * dx)
            .sum::<f64>();
        assert!((mean - 0.1_f64.exp()).abs() < 4e-4, "E[S]={mean}");
        assert!((cal.total_mass - 1.).abs() < 1e-12);
        assert!(cal.min_terminal_density() >= 0.);
        let call = try_price_fx_slv_vanilla_adi(&cal, 1., 5., true, &vc).unwrap();
        let put = try_price_fx_slv_vanilla_adi(&cal, 1., 5., false, &vc).unwrap();
        assert!((call.price - put.price - ((-0.05_f64).exp() - (-0.15_f64).exp())).abs() < 2e-11);
        (call.price - exact).abs()
    };
    let coarse = price(
        41,
        21,
        25,
        FxSlvVanillaAdiConfig {
            nx: 51,
            nv: 19,
            nt: 30,
        },
    );
    let fine = price(
        121,
        61,
        150,
        FxSlvVanillaAdiConfig {
            nx: 121,
            nv: 61,
            nt: 150,
        },
    );
    assert!(
        coarse < 0.02 && fine < 0.005 && fine < coarse,
        "coarse={coarse} fine={fine}"
    );
}

#[test]
fn seasoned_tarf_uses_the_known_accumulator_at_the_first_fixing() {
    let p = FxSlvHestonParams {
        spot: 1.,
        r_dom: 0.,
        r_for: 0.,
        mixing_factor: 0.,
        ..Default::default()
    };
    let cal = try_calibrate_fx_slv_adi(&p, 1., &|_, _| Ok(0.1), &small_adi_calibration()).unwrap();
    let cfg = FxSlvTarfAdiConfig {
        nx: 65,
        nv: 13,
        na: 8,
        steps_per_fixing: 10,
        rannacher_steps: 2,
    };
    let spec = FxSlvTarfSpec {
        strike: 0.25,
        target_cap: 0.125,
        fixing_cap: Some(0.03125),
        fixing_times: vec![0.25],
        redemption_style: TargetRedemptionStyle::ZeroKnockout,
        ..Default::default()
    };
    let mc_cfg = FxSlvMcConfig {
        n_paths: 500,
        steps_per_year: 40,
        seed: 42,
    };
    // The coupon reaches its cap except more than 25 standard deviations into the left tail.
    for (initial, expected) in [(0.093, 0.03125), (0.09375, 0.), (0.094, 0.), (0.125, 0.)] {
        let trade = FxSlvTarfSpec {
            initial_accumulated_gain: initial,
            ..spec.clone()
        };
        let adi = try_price_fx_slv_tarf_adi(&cal, &trade, &cfg).unwrap();
        let mc = try_price_fx_slv_tarf_mc(&cal, &trade, &mc_cfg).unwrap();
        assert!(
            (adi.npv - expected).abs() < 1e-12,
            "A0={initial} price={}",
            adi.npv
        );
        assert!((mc.npv - expected).abs() < 1e-12);
    }
    // C² smoothing at half of its positive half-width gives 459/512.
    let smooth = FxSlvTarfSpec {
        initial_accumulated_gain: 0.09325,
        smoothing_eps: 0.001,
        ..spec
    };
    let value = try_price_fx_slv_tarf_adi(&cal, &smooth, &cfg).unwrap().npv;
    assert!(
        (value - 0.03125 * 459. / 512.).abs() < 1e-12,
        "smooth={value}"
    );
}

#[test]
fn material_vanilla_bound_failure_retries_once_and_discards_the_trial_tape() {
    let _guard = TapeScope::guard();
    let d = TapeVar::from_f64;
    let p = FxSlvHestonParams {
        spot: d(1.),
        r_dom: d(0.03),
        r_for: d(0.01),
        v0: d(0.01),
        theta: d(0.01),
        kappa: d(1.),
        rho: d(-0.85),
        vol_of_vol: d(1.),
        mixing_factor: d(1.),
    };
    let cc = FxSlvAdiCalibrationConfig {
        nx: 17,
        nv: 7,
        nt: 6,
        predictor_corrector_steps: 1,
        ..Default::default()
    };
    let c = try_calibrate_fx_slv_adi(&p, 5., &|_, _| Ok(d(0.2)), &cc).unwrap();
    let k = TapeScope::with_active(|t| t.input(1.));
    let solve = |nt| {
        let before = TapeScope::with_active(|t| t.len());
        let v = try_price_fx_slv_vanilla_adi(
            &c,
            k,
            5.,
            false,
            &FxSlvVanillaAdiConfig { nx: 17, nv: 7, nt },
        )
        .unwrap();
        (v.price, TapeScope::with_active(|t| t.len()) - before)
    };
    let (price, count) = solve(6);
    let (refined, expected_ops) = solve(12);
    let reference = garman_kohlhagen_price(1., 1., 0.2, 5., 0.03, 0.01, false);
    assert!(
        (price.val() - reference).abs() < 0.01,
        "price={} reference={reference}",
        price.val()
    );
    assert_eq!(price.val(), refined.val());
    assert_eq!(count, expected_ops);
    let g = TapeScope::gradient_from(price - refined);
    assert!(g.gradient(k).abs() < 1e-12);
}

#[test]
fn continuous_tarf_barrier_level_ad_matches_the_absorbing_lognormal_law() {
    // At zero rates, a one-fixing positive coupon is an up-and-out call.
    // The drifted log density below b subtracts its image with weight e^(-b).
    let up_and_out = |h: f64| {
        let b = h.ln();
        let integral = |mean: f64| {
            let phi = |z: f64| <f64 as Real>::norm_cdf(z);
            (mean + 0.02).exp() * (phi((b - mean - 0.04) / 0.2) - phi((-mean - 0.04) / 0.2))
                - (phi((b - mean) / 0.2) - phi(-mean / 0.2))
        };
        integral(-0.02) - (-b).exp() * integral(2. * b - 0.02)
    };
    let d = Dual::<1>::from_value;
    let params = FxSlvHestonParams {
        spot: d(1.),
        r_dom: d(0.),
        r_for: d(0.),
        v0: d(0.04),
        theta: d(0.04),
        mixing_factor: d(0.),
        ..Default::default()
    };
    let cal = try_calibrate_fx_slv_adi(&params, 1., &|_, _| Ok(d(0.2)), &small_adi_calibration())
        .unwrap();
    let cfg = FxSlvTarfAdiConfig {
        nx: 201,
        nv: 11,
        na: 2,
        steps_per_fixing: 120,
        rannacher_steps: 2,
    };
    for (is_up_and_out, level, direction) in [
        (true, 1.2, FxTarfDirection::Bullish),
        (false, 1. / 1.2, FxTarfDirection::Bearish),
    ] {
        let trade = FxSlvTarfSpec {
            strike: d(1.),
            target_cap: d(2.),
            fixing_times: vec![1.],
            downside_leverage: d(0.),
            direction,
            redemption_style: TargetRedemptionStyle::FullCoupon,
            spot_barrier: Some(FxTarfSpotBarrier {
                level: Dual::variable(level, 0),
                is_up_and_out,
                monitoring: FxTarfBarrierMonitoring::Continuous,
            }),
            ..Default::default()
        };
        let value = try_price_fx_slv_tarf_adi(&cal, &trade, &cfg).unwrap().npv;
        // Put-call symmetry at S = K = 1 maps the down barrier to 1/H.
        let reference = |h: f64| up_and_out(if is_up_and_out { h } else { 1. / h });
        let bump = 1e-5;
        let expected = (reference(level + bump) - reference(level - bump)) / (2. * bump);
        assert!((value.val - reference(level)).abs() < 3e-6);
        assert!(
            (value.d[0] - expected).abs() < 2e-5,
            "H={level} {value:?} expected={expected}"
        );
    }
}
