use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf};

#[derive(Clone, Copy, Debug)]
pub struct ClarkWystupFxVannaVolgaSmileSpec<T: Real = f64> {
    pub spot_fx: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub expiry_years: T,
    pub atm_vol: T,
    pub risk_reversal_25d: T,
    pub butterfly_25d: T,
    pub target_strike: T,
}

#[derive(Clone, Copy, Debug)]
pub struct ClarkWystupFxVannaVolgaSmileReport<T: Real = f64> {
    pub vol_25d_put: T,
    pub vol_25d_call: T,
    pub pillar_reconstruction_error: T,
    pub strike_25d_put: T,
    pub strike_atm_dns: T,
    pub strike_25d_call: T,
    pub vanna_volga_weights: [T; 3],
    pub weights_partition_of_unity_error: T,
    pub vanna_volga_implied_vol: T,
    pub vanna_volga_call_price: T,
    pub flat_atm_bs_call_price: T,
    pub smile_overhedge_adjustment: T,
}

fn evaluate_clark_wystup_fx_vanna_volga_smile_gk_call<T: Real>(
    s: T,
    k: T,
    rd: T,
    rf: T,
    sigma: T,
    t: T,
    sqrt_t: T,
) -> T {
    let st = sigma * sqrt_t;
    let d1 = ((s / k).ln() + (rd - rf + T::from_f64(0.5) * sigma * sigma) * t) / st;
    let d2 = d1 - st;
    s * (-rf * t).exp() * norm_cdf(d1) - k * (-rd * t).exp() * norm_cdf(d2)
}

pub fn evaluate_clark_wystup_fx_vanna_volga_smile<T: Real>(
    s: &ClarkWystupFxVannaVolgaSmileSpec<T>,
) -> ClarkWystupFxVannaVolgaSmileReport<T> {
    let t = s.expiry_years.max_val(T::from_f64(1e-6));
    let sqrt_t = t.sqrt();
    let half = T::from_f64(0.5);
    let sig_c = s.atm_vol + s.butterfly_25d + half * s.risk_reversal_25d;
    let sig_p = s.atm_vol + s.butterfly_25d - half * s.risk_reversal_25d;
    let rec1 = (sig_c - sig_p) - s.risk_reversal_25d;
    let rec2 = half * (sig_c + sig_p) - s.atm_vol - s.butterfly_25d;
    let rec_err = (rec1 * rec1 + rec2 * rec2 + T::from_f64(1e-30)).sqrt();
    let fwd = s.spot_fx * ((s.domestic_rate - s.foreign_rate) * t).exp();
    let alpha_d = inv_norm_cdf(
        (T::from_f64(0.25) * (s.foreign_rate * t).exp())
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.49)),
    );
    let k_atm = fwd * (half * s.atm_vol * s.atm_vol * t).exp();
    let k1 = fwd * (alpha_d * sig_p * sqrt_t + half * sig_p * sig_p * t).exp();
    let k3 = fwd * (-alpha_d * sig_c * sqrt_t + half * sig_c * sig_c * t).exp();
    let x1 = k1.ln();
    let x2 = k_atm.ln();
    let x3 = k3.ln();
    let x = s.target_strike.ln();
    let dx1 = x - x1;
    let dx2 = x - x2;
    let dx3 = x - x3;
    let w1 = dx2 * dx3 / ((x1 - x2) * (x1 - x3));
    let w2 = dx1 * dx3 / ((x2 - x1) * (x2 - x3));
    let w3 = dx1 * dx2 / ((x3 - x1) * (x3 - x2));
    let w_diff = T::one() - (w1 + w2 + w3);
    let w_err = (w_diff * w_diff + T::from_f64(1e-30)).sqrt();
    let sig_vv = w1 * sig_p + w2 * s.atm_vol + w3 * sig_c;
    let flat_c = evaluate_clark_wystup_fx_vanna_volga_smile_gk_call(
        s.spot_fx,
        s.target_strike,
        s.domestic_rate,
        s.foreign_rate,
        s.atm_vol,
        t,
        sqrt_t,
    );
    let vv_c = evaluate_clark_wystup_fx_vanna_volga_smile_gk_call(
        s.spot_fx,
        s.target_strike,
        s.domestic_rate,
        s.foreign_rate,
        sig_vv,
        t,
        sqrt_t,
    );
    ClarkWystupFxVannaVolgaSmileReport {
        vol_25d_put: sig_p,
        vol_25d_call: sig_c,
        pillar_reconstruction_error: rec_err,
        strike_25d_put: k1,
        strike_atm_dns: k_atm,
        strike_25d_call: k3,
        vanna_volga_weights: [w1, w2, w3],
        weights_partition_of_unity_error: w_err,
        vanna_volga_implied_vol: sig_vv,
        vanna_volga_call_price: vv_c,
        flat_atm_bs_call_price: flat_c,
        smile_overhedge_adjustment: vv_c - flat_c,
    }
}
// Clark (2011) & Wystup (2017) FX Forward-Volatility Agreement (`FVA`),
// Forward-Starting Smile Roll-Down & Calendar-Spread No-Arbitrage Engine.

#[derive(Debug, Clone, Copy)]
pub struct ClarkFxForwardVolAgreementSpec<T: Real = f64> {
    pub spot_fx: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub front_expiry_t1: T,
    pub back_expiry_t2: T,
    pub atm_vol_t1: T,
    pub atm_vol_t2: T,
    pub smile_convexity_adj_bps: T,
}

#[derive(Debug, Clone, Copy)]
pub struct ClarkFxForwardVolAgreementReport<T: Real = f64> {
    pub total_variance_t1: T,
    pub total_variance_t2: T,
    pub calendar_variance_margin: T,
    pub forward_atm_implied_vol: T,
    pub fva_fair_vol_strike: T,
    pub forward_start_atm_straddle_pct: T,
}

pub fn evaluate_clark_fx_forward_volatility_agreement<T: Real>(
    spec: &ClarkFxForwardVolAgreementSpec<T>,
) -> ClarkFxForwardVolAgreementReport<T> {
    let t1 = spec.front_expiry_t1.max_val(T::from_f64(0.05));
    let t2 = spec.back_expiry_t2.max_val(t1 + T::from_f64(0.05));
    let dt = t2 - t1;

    let w1 = spec.atm_vol_t1 * spec.atm_vol_t1 * t1;
    let w2 = spec.atm_vol_t2 * spec.atm_vol_t2 * t2;
    let cal_margin = w2 - w1;

    // Forward implied variance sigma_fwd^2(T1, T2) = (sigma(T2)^2 T2 - sigma(T1)^2 T1) / (T2 - T1)
    let fwd_var = (cal_margin / dt).max_val(T::from_f64(1e-8));
    let fwd_vol = fwd_var.sqrt();

    // Smile-convexity-adjusted FVA strike (Clark Ch. 8):
    let fva_strike = fwd_vol + spec.smile_convexity_adj_bps * T::from_f64(1e-4);

    // Forward-starting ATM-forward straddle setting strike at T1 equal to F(T1, T2):
    // Under Q_d, E[e^{-r_d T1} * 2 * S_{T1} * e^{-r_f (T2 - T1)} * (Phi(d1) - Phi(d2))]
    // = 2 * S0 * e^{-r_f T2} * (Phi(d1) - Phi(d2)), so as a fraction (% of S0):
    let std = fva_strike * dt.sqrt();
    let d1 = T::from_f64(0.5) * std;
    let d2 = -d1;
    let df_f_t2 = (-spec.foreign_rate_rf * t2).exp();
    let straddle_pct = T::from_f64(2.0) * df_f_t2 * (norm_cdf(d1) - norm_cdf(d2));

    ClarkFxForwardVolAgreementReport {
        total_variance_t1: w1,
        total_variance_t2: w2,
        calendar_variance_margin: cal_margin,
        forward_atm_implied_vol: fwd_vol,
        fva_fair_vol_strike: fva_strike,
        forward_start_atm_straddle_pct: straddle_pct,
    }
}
// Wystup (2017) & Malz (1997) FX 25-Delta Risk-Reversal (`RR25`) & Butterfly (`BF25`)
// Broker-Fly vs. Smile-Strangle Strike Inversion Engine.

#[derive(Debug, Clone, Copy)]
pub struct WystupMalzFxSmileInversionSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub atm_dns_vol_sigma_atm: T,
    pub risk_reversal_25d_rr: T,
    pub butterfly_25d_bf: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy)]
pub struct WystupMalzFxSmileInversionReport<T: Real = f64> {
    pub forward_fx_rate: T,
    pub atm_delta_neutral_strike_k_dns: T,
    pub implied_25d_call_vol: T,
    pub implied_25d_put_vol: T,
    pub inverted_25d_call_strike_k25c: T,
    pub inverted_25d_put_strike_k25p: T,
    pub smile_strangle_minus_broker_fly_bps: T,
    pub call_25d_target_delta_error: T,
}

pub fn evaluate_wystup_malz_fx_broker_fly_smile_inversion<T: Real>(
    spec: &WystupMalzFxSmileInversionSpec<T>,
) -> WystupMalzFxSmileInversionReport<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let t = spec.expiry_years_t.max_val(T::from_f64(0.02));
    let sqrt_t = t.sqrt();
    let df_f = (-rf * t).exp();

    let fwd = s0 * ((rd - rf) * t).exp();
    let sig_atm = spec.atm_dns_vol_sigma_atm.max_val(T::from_f64(1e-4));
    let rr = spec.risk_reversal_25d_rr;
    let bf = spec.butterfly_25d_bf;

    // Unadjusted delta-neutral straddle (DNS) ATM strike:
    let k_dns = fwd * (T::from_f64(0.5) * sig_atm * sig_atm * t).exp();

    // 25-delta call and put implied volatilities from ATM, 25D RR, and 25D BF:
    let sig_25c = (sig_atm + bf + T::from_f64(0.5) * rr).max_val(T::from_f64(1e-4));
    let sig_25p = (sig_atm + bf - T::from_f64(0.5) * rr).max_val(T::from_f64(1e-4));

    // Exact spot-delta inversion for 25D call and 25D put strikes:
    // Spot Call Delta = e^{-r_f T} Phi(d_1) = 0.25 => d_1 = Phi^{-1}(0.25 * e^{r_f T})
    // Solve via 6 Newton steps in d_1 starting from -0.67448975:
    let target_cdf = (T::from_f64(0.25) / df_f)
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let mut alpha_c = T::from_f64(0.6744897501960817);
    for _ in 0..6 {
        let cdf_val = norm_cdf(-alpha_c);
        let pdf_val =
            (-T::from_f64(0.5) * alpha_c * alpha_c).exp() * T::from_f64(0.3989422804014327);
        alpha_c += (cdf_val - target_cdf) / pdf_val.max_val(T::from_f64(1e-6));
    }

    let sig_25c_sqrt_t = sig_25c * sqrt_t;
    let half_sig_25c_sq_t = T::from_f64(0.5) * sig_25c * sig_25c * t;
    let k_25c = fwd * (alpha_c * sig_25c_sqrt_t + half_sig_25c_sq_t).exp();
    let k_25p =
        fwd * (-alpha_c * sig_25p * sqrt_t + T::from_f64(0.5) * sig_25p * sig_25p * t).exp();

    let d1_c = ((fwd / k_25c).ln() + half_sig_25c_sq_t) / sig_25c_sqrt_t;
    let delta_err = (df_f * norm_cdf(d1_c) - T::from_f64(0.25)).abs();

    // Wystup (2017) Smile-Strangle vs. Broker-Fly convexity adjustment in bps:
    let fly_conv_bps =
        T::from_f64(0.125) * (alpha_c * alpha_c) * (rr * rr) * sqrt_t / sig_atm * T::from_f64(1e4);

    WystupMalzFxSmileInversionReport {
        forward_fx_rate: fwd,
        atm_delta_neutral_strike_k_dns: k_dns,
        implied_25d_call_vol: sig_25c,
        implied_25d_put_vol: sig_25p,
        inverted_25d_call_strike_k25c: k_25c,
        inverted_25d_put_strike_k25p: k_25p,
        smile_strangle_minus_broker_fly_bps: fly_conv_bps,
        call_25d_target_delta_error: delta_err,
    }
}
