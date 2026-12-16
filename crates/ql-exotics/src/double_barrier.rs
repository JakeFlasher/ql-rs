use crate::digital_american::exp_power_times_norm_cdf_diff;
use ql_ad::Real;
use ql_instruments::OptionType;
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DoubleBarrierType {
    KnockOut,
    KnockIn,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DoubleBarrierOptionSpec<T: Real> {
    pub option_type: OptionType,
    pub barrier_type: DoubleBarrierType,
    pub spot: T,
    pub strike: T,
    pub barrier_lo: T,
    pub barrier_hi: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry: T,
    pub series_terms: i32,
}

pub fn price_double_barrier_option<T: Real>(spec: &DoubleBarrierOptionSpec<T>) -> T {
    let vanilla = black_scholes_price(
        spec.spot,
        spec.strike,
        spec.vol,
        spec.expiry,
        spec.rate,
        spec.div_yield,
        spec.option_type.is_call(),
    );
    if spec.spot.val() <= spec.barrier_lo.val() || spec.spot.val() >= spec.barrier_hi.val() {
        return match spec.barrier_type {
            DoubleBarrierType::KnockOut => T::zero(),
            DoubleBarrierType::KnockIn => vanilla,
        };
    }
    if spec.expiry.val() <= 0.0 {
        return match spec.barrier_type {
            DoubleBarrierType::KnockOut => vanilla,
            DoubleBarrierType::KnockIn => T::zero(),
        };
    }
    if spec.vol.val() <= 0.0 {
        let fwd = spec.spot * ((spec.rate - spec.div_yield) * spec.expiry).exp();
        let ko = if fwd.val() > spec.barrier_lo.val() && fwd.val() < spec.barrier_hi.val() {
            vanilla
        } else {
            T::zero()
        };
        return match spec.barrier_type {
            DoubleBarrierType::KnockOut => ko,
            DoubleBarrierType::KnockIn => vanilla - ko,
        };
    }
    let std = spec.vol * spec.expiry.sqrt();
    let sig2 = spec.vol * spec.vol;
    let b = spec.rate - spec.div_yield;
    let mu1 = b * 2.0 / sig2 + 1.0;
    let mu2 = mu1 - 2.0;
    let bsig = (b + sig2 * 0.5) * spec.expiry / std;
    let ln_ratio = (spec.barrier_hi / spec.barrier_lo).ln();
    let ln_l = spec.barrier_lo.ln();
    let ln_s = spec.spot.ln();
    let ln_l_minus_s = ln_l - ln_s;
    let ns = spec.series_terms.max(1);
    let mut acc1 = T::zero();
    let mut acc2 = T::zero();
    if spec.option_type.is_call() {
        if spec.strike.val() >= spec.barrier_hi.val() {
            acc1 = T::zero();
            acc2 = T::zero();
        } else {
            let bound = spec.strike.max_val(spec.barrier_lo);
            let base_d1 = (spec.spot / bound).ln();
            let base_d2 = (spec.spot / spec.barrier_hi).ln();
            let base_d3 = (spec.barrier_lo * spec.barrier_lo / (bound * spec.spot)).ln();
            let base_d4 = (spec.barrier_lo * spec.barrier_lo / (spec.barrier_hi * spec.spot)).ln();
            for n in -ns..=ns {
                let nf = n as f64;
                let n_ratio = ln_ratio * nf;
                let shift = n_ratio * 2.0;
                let d1 = (base_d1 + shift) / std + bsig;
                let d2 = (base_d2 + shift) / std + bsig;
                let d3 = (base_d3 - shift) / std + bsig;
                let d4 = (base_d4 - shift) / std + bsig;
                let log_w1a = mu1 * n_ratio;
                let log_w2a = mu2 * n_ratio;
                let log_w1b = mu1 * (ln_l_minus_s - n_ratio);
                let log_w2b = mu2 * (ln_l_minus_s - n_ratio);
                acc1 += exp_power_times_norm_cdf_diff(log_w1a, d1, d2)
                    - exp_power_times_norm_cdf_diff(log_w1b, d3, d4);
                acc2 += exp_power_times_norm_cdf_diff(log_w2a, d1 - std, d2 - std)
                    - exp_power_times_norm_cdf_diff(log_w2b, d3 - std, d4 - std);
            }
        }
    } else if spec.strike.val() <= spec.barrier_lo.val() {
        acc1 = T::zero();
        acc2 = T::zero();
    } else {
        let bound = spec.strike.min_val(spec.barrier_hi);
        let base_y1 = (spec.spot / spec.barrier_lo).ln();
        let base_y2 = (spec.spot / bound).ln();
        let base_y3 = (spec.barrier_lo / spec.spot).ln();
        let base_y4 = (spec.barrier_lo * spec.barrier_lo / (bound * spec.spot)).ln();
        for n in -ns..=ns {
            let nf = n as f64;
            let n_ratio = ln_ratio * nf;
            let shift = n_ratio * 2.0;
            let y1 = (base_y1 + shift) / std + bsig;
            let y2 = (base_y2 + shift) / std + bsig;
            let y3 = (base_y3 - shift) / std + bsig;
            let y4 = (base_y4 - shift) / std + bsig;
            let log_w1a = mu1 * n_ratio;
            let log_w2a = mu2 * n_ratio;
            let log_w1b = mu1 * (ln_l_minus_s - n_ratio);
            let log_w2b = mu2 * (ln_l_minus_s - n_ratio);
            acc1 += exp_power_times_norm_cdf_diff(log_w2a, y1 - std, y2 - std)
                - exp_power_times_norm_cdf_diff(log_w2b, y3 - std, y4 - std);
            acc2 += exp_power_times_norm_cdf_diff(log_w1a, y1, y2)
                - exp_power_times_norm_cdf_diff(log_w1b, y3, y4);
        }
    }
    let df_q = (-spec.div_yield * spec.expiry).exp();
    let df_r = (-spec.rate * spec.expiry).exp();
    let ko = if spec.option_type.is_call() {
        (spec.spot * df_q * acc1 - spec.strike * df_r * acc2).max_val(T::zero())
    } else {
        (spec.strike * df_r * acc1 - spec.spot * df_q * acc2).max_val(T::zero())
    };
    match spec.barrier_type {
        DoubleBarrierType::KnockOut => ko,
        DoubleBarrierType::KnockIn => vanilla - ko,
    }
}
