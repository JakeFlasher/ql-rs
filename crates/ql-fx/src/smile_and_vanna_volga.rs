use crate::{
    ClarkFxDeltaConventionSpec, FxSmileQuote, FxVannaVolgaSmile, black_delta::vv_weight,
    calibrate_clark_fx_delta_smile, garman_kohlhagen_price, garman_kohlhagen_spot_delta,
};
use ql_ad::Real;

#[derive(Clone, Copy, Debug)]
pub struct ClarkWystupFxVannaVolgaSmileSpec<T: Real = f64> {
    pub spot_fx: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub expiry_years: T,
    pub atm_vol: T,
    pub risk_reversal_25d: T,
    /// Mean of the two wing volatilities less ATM.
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

/// Castagna and Mercurio (2007), Eq. 11. The report uses the first-order
/// log-strike interpolation of implied volatility. When all strikes coincide
/// the ATM quote carries unit weight.
pub fn evaluate_clark_wystup_fx_vanna_volga_smile<T: Real>(
    s: &ClarkWystupFxVannaVolgaSmileSpec<T>,
) -> ClarkWystupFxVannaVolgaSmileReport<T> {
    let q = FxSmileQuote {
        atm_vol: s.atm_vol,
        rr_25d: s.risk_reversal_25d,
        bf_25d: s.butterfly_25d,
    };
    let m = FxVannaVolgaSmile::new(
        s.spot_fx,
        s.domestic_rate,
        s.foreign_rate,
        s.expiry_years,
        q,
    );
    let rr = (m.sigma3 - m.sigma1) - q.rr_25d;
    let bf = (m.sigma1 + m.sigma3) * 0.5 - q.atm_vol - q.bf_25d;
    let rec_err = if rr.val() == 0. && bf.val() == 0. {
        T::zero()
    } else {
        ql_math::scaled_math::hypot(rr, bf)
    };
    let k = s.target_strike;
    let [a, b, c] = if m.has_degenerate_pillars() {
        [T::zero(), T::one(), T::zero()]
    } else {
        let (a, c) = m.wing_weights(k);
        [a, vv_weight(k, m.k2, m.k1, m.k3), c]
    };
    let sig_vv = m.sigma2 + a * (m.sigma1 - m.sigma2) + c * (m.sigma3 - m.sigma2);
    let price = |vol| {
        garman_kohlhagen_price(
            s.spot_fx,
            k,
            vol,
            s.expiry_years,
            s.domestic_rate,
            s.foreign_rate,
            true,
        )
    };
    let flat = price(m.sigma2);
    let premium = price(sig_vv);
    ClarkWystupFxVannaVolgaSmileReport {
        vol_25d_put: m.sigma1,
        vol_25d_call: m.sigma3,
        pillar_reconstruction_error: rec_err,
        strike_25d_put: m.k1,
        strike_atm_dns: m.k2,
        strike_25d_call: m.k3,
        vanna_volga_weights: [a, b, c],
        weights_partition_of_unity_error: (T::one() - (a + b + c)).abs(),
        vanna_volga_implied_vol: sig_vv,
        vanna_volga_call_price: premium,
        flat_atm_bs_call_price: flat,
        smile_overhedge_adjustment: premium - flat,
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

/// Quotes use the supplied expiry times, including a reset today. A negative
/// calendar margin remains visible and gives a zero forward volatility.
/// At coincident dates equal quotes use the flat-volatility limit. Inconsistent
/// coincident quotes or invalid date ordering give a NaN forward volatility.
pub fn evaluate_clark_fx_forward_volatility_agreement<T: Real>(
    spec: &ClarkFxForwardVolAgreementSpec<T>,
) -> ClarkFxForwardVolAgreementReport<T> {
    let t1 = spec.front_expiry_t1;
    let t2 = spec.back_expiry_t2;
    let dt = t2 - t1;
    let v1 = spec.atm_vol_t1;
    let v2 = spec.atm_vol_t2;
    let w1 = v1 * v1 * t1;
    let w2 = v2 * v2 * t2;
    // Keep both products through cancellation, including active time inputs.
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let cal_margin = ql_ad::sum_products(&[(one, [v2, v2, t2]), (-one, [v1, v1, t1])]);
    let fwd_vol = if t1.val() >= 0. && dt.val() == 0. && v1.val() == v2.val() {
        v2
    } else if dt.val() <= 0. || t1.val() < 0. {
        T::from_f64(f64::NAN)
    } else if cal_margin.val() <= 0. {
        T::zero()
    } else {
        (cal_margin / dt).sqrt()
    };

    // Smile-convexity-adjusted FVA strike (Clark Ch. 8):
    let fva_strike = fwd_vol + spec.smile_convexity_adj_bps * T::from_f64(1e-4);

    // Forward-starting ATM-forward straddle setting strike at T1 equal to F(T1, T2):
    // Under Q_d, E[e^{-r_d T1} * 2 * S_{T1} * e^{-r_f (T2 - T1)} * (Phi(d1) - Phi(d2))]
    // = 2 * S0 * e^{-r_f T2} * (Phi(d1) - Phi(d2)), so as a fraction (% of S0):
    let df_f_t2 = (-spec.foreign_rate_rf * t2).exp();
    let straddle_pct =
        df_f_t2 * 2. * ql_vol::black76_undiscounted(T::one(), T::one(), fva_strike, dt, true);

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
    /// Quoted broker fly. Add to ATM to obtain the market-strangle volatility.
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

/// Unadjusted spot deltas and a delta-neutral ATM. Match the market
/// strangle premium on its original strikes (Reiswich and Wystup, Eq. 25).
/// The regular Clark calibration supplies the smile's own 25-delta strikes.
/// Failed fits leave the dependent fields NaN.
pub fn evaluate_wystup_malz_fx_broker_fly_smile_inversion<T: Real>(
    spec: &WystupMalzFxSmileInversionSpec<T>,
) -> WystupMalzFxSmileInversionReport<T> {
    let spot = spec.spot_fx_s0;
    let (rd, rf) = (spec.domestic_rate_rd, spec.foreign_rate_rf);
    let t = spec.expiry_years_t;
    let fwd = crate::black_delta::forward_level(spot, (rd - rf) * t);
    let atm = spec.atm_dns_vol_sigma_atm;
    let rr = spec.risk_reversal_25d_rr;
    let width = atm * t.sqrt();
    let fit = calibrate_clark_fx_delta_smile(&ClarkFxDeltaConventionSpec {
        spot,
        r_dom: rd,
        r_for: rf,
        expiry: t,
        atm_vol: atm,
        rr_25d: rr,
        market_strangle_25d: spec.butterfly_25d_bf,
        is_premium_included_delta: false,
        is_forward_delta: false,
        query_strike: crate::black_delta::forward_level(fwd, width * width * 0.5),
    });
    let mean = atm + fit.calibrated_smile_bf_25d;
    let call = mean + rr * 0.5;
    let delta = garman_kohlhagen_spot_delta(spot, fit.k_25d_call_smile, call, t, rd, rf, true);
    WystupMalzFxSmileInversionReport {
        forward_fx_rate: fwd,
        atm_delta_neutral_strike_k_dns: fit.k_atm_dns,
        implied_25d_call_vol: call,
        implied_25d_put_vol: mean - rr * 0.5,
        inverted_25d_call_strike_k25c: fit.k_25d_call_smile,
        inverted_25d_put_strike_k25p: fit.k_25d_put_smile,
        smile_strangle_minus_broker_fly_bps: -fit.strangle_convexity_spread * 1e4,
        call_25d_target_delta_error: (delta - 0.25).abs(),
    }
}
