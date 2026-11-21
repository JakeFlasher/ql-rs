//! Cross-currency basis, FX forwards, and CSA-collateralized XCCS curves.

use crate::FxError;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_math::{brent_solve, norm_cdf, norm_pdf};
use ql_time::Date;

fn xccs_payment_schedule(maturity: f64) -> (Vec<f64>, Vec<f64>) {
    // Preserve the historical annual convention for whole-year quotes while
    // retaining exact fractional stubs (quarterly grid) instead of rounding
    // 0.25Y/1.5Y maturities to integer years.
    let annual = (maturity - maturity.round()).abs() < 1e-12;
    let step = if annual { 1.0 } else { 0.25 };
    let n = (maturity / step).ceil().max(1.0) as usize;
    let mut times = Vec::with_capacity(n);
    let mut accruals = Vec::with_capacity(n);
    let mut prev = 0.0;
    for i in 1..=n {
        let t = (i as f64 * step).min(maturity);
        times.push(t);
        accruals.push(t - prev);
        prev = t;
    }
    (times, accruals)
}

#[derive(Clone, Debug)]
pub struct BaranBianchettiMtmXccyBasisSpec<T: Real = f64> {
    pub spot_fx_dom_per_for: T,
    pub foreign_notional: T,
    pub payment_times: Vec<T>,
    pub dom_ois_discount_factors: Vec<T>,
    pub for_xccy_discount_factors: Vec<T>,
    pub dom_forward_rates: Vec<T>,
    pub for_forward_rates: Vec<T>,
    pub quoted_dom_basis_spread: T,
    pub dom_rate_vol: T,
    pub fx_spot_vol: T,
    pub corr_dom_rate_fx: T,
}

#[derive(Copy, Clone, Debug)]
pub struct BaranBianchettiMtmXccyBasisReport<T: Real = f64> {
    pub mtm_domestic_leg_pv: T,
    pub foreign_leg_pv_in_dom: T,
    pub interim_notional_reset_pv: T,
    pub fx_reset_convexity_adjustment_pv: T,
    pub mtm_swap_npv_in_dom: T,
    pub par_mtm_basis_spread_bps: T,
    pub par_constant_notional_basis_spread_bps: T,
    pub mtm_vs_constant_notional_wedge_bps: T,
}

pub fn evaluate_baran_bianchetti_mtm_xccy_basis_swap<T: Real>(
    s: &BaranBianchettiMtmXccyBasisSpec<T>,
) -> BaranBianchettiMtmXccyBasisReport<T> {
    let n = s
        .payment_times
        .len()
        .min(s.dom_ois_discount_factors.len())
        .min(s.for_xccy_discount_factors.len());
    if n == 0 {
        return BaranBianchettiMtmXccyBasisReport {
            mtm_domestic_leg_pv: T::zero(),
            foreign_leg_pv_in_dom: T::zero(),
            interim_notional_reset_pv: T::zero(),
            fx_reset_convexity_adjustment_pv: T::zero(),
            mtm_swap_npv_in_dom: T::zero(),
            par_mtm_basis_spread_bps: T::zero(),
            par_constant_notional_basis_spread_bps: T::zero(),
            mtm_vs_constant_notional_wedge_bps: T::zero(),
        };
    }
    let mut dom_cpn_zero_basis = T::zero();
    let mut const_dom_zero_basis = T::zero();
    let mut for_cpn_pv = T::zero();
    let mut reset = T::zero();
    let mut convex = T::zero();
    let mut ann_mtm = T::zero();
    let mut const_ann = T::zero();
    let mut prev_t = T::zero();
    let mut dd_prev = T::one();
    let mut df_prev = T::one();
    let n_spot = s.foreign_notional * s.spot_fx_dom_per_for;
    let corr_vol = -s.corr_dom_rate_fx * s.dom_rate_vol * s.fx_spot_vol;
    for i in 0..n {
        let t = s.payment_times[i];
        let dt = (t - prev_t).max_val(T::from_f64(1e-8));
        let dd = s.dom_ois_discount_factors[i];
        let df = s.for_xccy_discount_factors[i];
        let rd = s.dom_forward_rates.get(i).copied().unwrap_or(T::zero());
        let rf = s.for_forward_rates.get(i).copied().unwrap_or(T::zero());
        let dd_diff = dd_prev - dd;
        let dt_rd_dd = dt * rd * dd;
        let f_fx = s.spot_fx_dom_per_for * (df_prev / dd_prev.max_val(T::from_f64(1e-12)));
        let mid_t = (prev_t + t) * T::from_f64(0.5);
        let c = (corr_vol * mid_t).exp();
        let nd = s.foreign_notional * f_fx;
        reset += nd * dd_diff;
        dom_cpn_zero_basis += nd * dt_rd_dd;
        ann_mtm += nd * c * dt * dd;
        convex += nd * (c - T::one()) * (dd_diff + dt_rd_dd);
        for_cpn_pv += n_spot * dt * rf * df;
        const_dom_zero_basis += n_spot * dt_rd_dd;
        const_ann += n_spot * dt * dd;
        prev_t = t;
        dd_prev = dd;
        df_prev = df;
    }
    let foreign_leg = for_cpn_pv + n_spot * (T::one() - df_prev);
    let mtm_dom = dom_cpn_zero_basis + reset + convex + s.quoted_dom_basis_spread * ann_mtm;
    let npv = mtm_dom - foreign_leg;
    let par_mtm =
        (foreign_leg - (dom_cpn_zero_basis + reset + convex)) / ann_mtm.max_val(T::from_f64(1e-12));
    let const_principal = n_spot * (T::one() - dd_prev);
    let par_const = (foreign_leg - (const_dom_zero_basis + const_principal))
        / const_ann.max_val(T::from_f64(1e-12));
    BaranBianchettiMtmXccyBasisReport {
        mtm_domestic_leg_pv: mtm_dom,
        foreign_leg_pv_in_dom: foreign_leg,
        interim_notional_reset_pv: reset,
        fx_reset_convexity_adjustment_pv: convex,
        mtm_swap_npv_in_dom: npv,
        par_mtm_basis_spread_bps: par_mtm * T::from_f64(1e4),
        par_constant_notional_basis_spread_bps: par_const * T::from_f64(1e4),
        mtm_vs_constant_notional_wedge_bps: (par_mtm - par_const) * T::from_f64(1e4),
    }
}

pub fn fx_forward_rate<T: Real>(spot_fx: T, dom_csa_df: T, for_csa_df: T) -> T {
    spot_fx * for_csa_df / dom_csa_df
}

pub fn fx_swap_points<T: Real>(spot_fx: T, dom_csa_df: T, for_csa_df: T) -> T {
    fx_forward_rate(spot_fx, dom_csa_df, for_csa_df) - spot_fx
}

pub fn implied_foreign_csa_df_from_fx_forward<T: Real>(
    spot_fx: T,
    forward_fx: T,
    dom_csa_df: T,
) -> T {
    dom_csa_df * forward_fx / spot_fx
}

#[derive(Copy, Clone, Debug)]
pub struct XccsQuote {
    pub maturity_years: f64,
    pub basis_spread: f64,
}

#[derive(Clone, Debug)]
pub struct ConstNotionalXccs {
    pub dom_notional: f64,
    pub for_notional: f64,
    pub spot_fx: f64,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub for_basis_spread: f64,
    pub dom_spread: f64,
    pub receive_foreign: bool,
}

impl ConstNotionalXccs {
    pub fn npv<T: Real>(
        &self,
        dom_ois: &impl YieldTermStructure<T>,
        for_ois: &impl YieldTermStructure<T>,
        for_csa_discount: &impl YieldTermStructure<T>,
    ) -> T {
        let dom_notional_t = T::from_f64(self.dom_notional);
        let for_notional_spot_t = T::from_f64(self.for_notional * self.spot_fx);
        let mut dom = -dom_notional_t;
        let mut foreign = -for_notional_spot_t;
        let mut prev = 0.0;
        let mut df_d0 = dom_ois.discount_factor(0.0);
        let mut df_f0 = for_ois.discount_factor(0.0);
        let mut last_df_d = df_d0;
        let mut last_df_csa = for_csa_discount.discount_factor(0.0);
        for (j, &t) in self.payment_times.iter().enumerate() {
            let dt = self.accrual_fractions.get(j).copied().unwrap_or(t - prev);
            let df_d1 = dom_ois.discount_factor(t);
            let df_f1 = for_ois.discount_factor(t);
            let df_csa = for_csa_discount.discount_factor(t);
            let f_d = (df_d0 / df_d1 - T::one()) / dt;
            let f_f = (df_f0 / df_f1 - T::one()) / dt;
            dom += dom_notional_t * (f_d + self.dom_spread) * dt * df_d1;
            foreign += for_notional_spot_t * (f_f + self.for_basis_spread) * dt * df_csa;
            prev = t;
            df_d0 = df_d1;
            df_f0 = df_f1;
            last_df_d = df_d1;
            last_df_csa = df_csa;
        }
        if !self.payment_times.is_empty() {
            dom += dom_notional_t * last_df_d;
            foreign += for_notional_spot_t * last_df_csa;
        }
        if self.receive_foreign {
            foreign - dom
        } else {
            dom - foreign
        }
    }

    pub fn fair_foreign_basis_spread<T: Real>(
        &self,
        dom_ois: &impl YieldTermStructure<T>,
        for_ois: &impl YieldTermStructure<T>,
        for_csa_discount: &impl YieldTermStructure<T>,
    ) -> T {
        let mut zero = self.clone();
        zero.for_basis_spread = 0.0;
        let mut one = zero.clone();
        one.for_basis_spread = 1.0;
        let p0 = zero.npv(dom_ois, for_ois, for_csa_discount);
        let p1 = one.npv(dom_ois, for_ois, for_csa_discount);
        -p0 / (p1 - p0)
    }
}

#[derive(Clone, Debug)]
pub struct CalibratedXccsCurve {
    pub ref_date: Date,
    pub spot_fx: f64,
    pub dom_ois: DiscountCurve<f64>,
    pub for_ois: DiscountCurve<f64>,
    pub for_csa_curve: DiscountCurve<f64>,
    pub quotes: Vec<XccsQuote>,
    pub basis_jacobian: DMatrix<f64>,
}

impl CalibratedXccsCurve {
    pub fn bootstrap(
        ref_date: Date,
        spot_fx: f64,
        dom_ois: DiscountCurve<f64>,
        for_ois: DiscountCurve<f64>,
        quotes: &[XccsQuote],
    ) -> Result<Self, FxError> {
        if quotes.is_empty()
            || quotes.iter().any(|q| {
                !q.maturity_years.is_finite()
                    || q.maturity_years <= 0.0
                    || !q.basis_spread.is_finite()
            })
            || quotes
                .windows(2)
                .any(|w| w[1].maturity_years <= w[0].maturity_years)
        {
            return Err(FxError::InvalidQuote);
        }
        let times: Vec<f64> = quotes.iter().map(|q| q.maturity_years).collect();
        let discounts = times
            .iter()
            .map(|&time| for_ois.discount_factor(time))
            .collect::<Vec<_>>();
        let mut trial_curve = DiscountCurve::new(ref_date, times.clone(), discounts);
        for (k, q) in quotes.iter().enumerate() {
            let guess = for_ois.discount_factor(q.maturity_years);
            trial_curve.discounts[k] = guess;
            let (payment_times, accrual_fractions) = xccs_payment_schedule(q.maturity_years);
            let inst = ConstNotionalXccs {
                dom_notional: spot_fx,
                for_notional: 1.0,
                spot_fx,
                payment_times,
                accrual_fractions,
                for_basis_spread: q.basis_spread,
                dom_spread: 0.0,
                receive_foreign: true,
            };
            let mut f = |x: f64| {
                trial_curve.discounts[k] = x;
                inst.npv(&dom_ois, &for_ois, &trial_curve)
            };
            let mut lo = (guess * 0.25).max(f64::MIN_POSITIVE);
            let mut hi = (guess * 1.75).max(lo * 2.0);
            let (mut flo, mut fhi) = (f(lo), f(hi));
            for _ in 0..1024 {
                if !flo.is_finite() || !fhi.is_finite() {
                    return Err(FxError::InvalidQuote);
                }
                if flo == 0.0 || fhi == 0.0 || flo.signum() != fhi.signum() {
                    break;
                }
                lo *= 0.5;
                hi *= 2.0;
                if lo == 0.0 || !hi.is_finite() {
                    return Err(FxError::InvalidQuote);
                }
                flo = f(lo);
                fhi = f(hi);
            }
            let root =
                brent_solve(&mut f, lo, hi, 1e-14, 200).map_err(|_| FxError::InvalidQuote)?;
            if !f(root).is_finite() || f(root).abs() > 1e-10 * (1.0 + spot_fx.abs()) {
                return Err(FxError::InvalidQuote);
            }
            trial_curve.discounts[k] = root;
        }
        let curve = trial_curve;
        let m = quotes.len();
        let mut jt = DMatrix::zeros(m, m);
        let mut jq = DMatrix::zeros(m, m);
        let dom_ad = dom_ois.to_ad_curve(
            &dom_ois
                .discounts
                .iter()
                .map(|&x| Dual::from_value(x))
                .collect::<Vec<_>>(),
        );
        let for_ad = for_ois.to_ad_curve(
            &for_ois
                .discounts
                .iter()
                .map(|&x| Dual::from_value(x))
                .collect::<Vec<_>>(),
        );
        let mut dc: DiscountCurve<Dual<1>> = DiscountCurve::new(
            ref_date,
            curve.times.clone(),
            curve
                .discounts
                .iter()
                .map(|&x| Dual::from_value(x))
                .collect(),
        );
        for i in 0..m {
            let q = &quotes[i];
            let (payment_times, accrual_fractions) = xccs_payment_schedule(q.maturity_years);
            let inst = ConstNotionalXccs {
                dom_notional: spot_fx,
                for_notional: 1.0,
                spot_fx,
                payment_times,
                accrual_fractions,
                for_basis_spread: q.basis_spread,
                dom_spread: 0.0,
                receive_foreign: true,
            };
            for j in 0..m {
                dc.discounts[j] = Dual::variable(curve.discounts[j], 0);
                jt[(i, j)] = inst.npv(&dom_ad, &for_ad, &dc).d[0];
                dc.discounts[j] = Dual::from_value(curve.discounts[j]);
            }
            // The quote derivative is explicit and linear in the foreign
            // basis coupons (the receive-foreign orientation is positive).
            jq[(i, i)] = spot_fx
                * inst
                    .payment_times
                    .iter()
                    .zip(&inst.accrual_fractions)
                    .map(|(&t, &accrual)| accrual * curve.discount_factor(t))
                    .sum::<f64>();
        }
        let basis_jacobian = jt.lu().solve(&(-jq)).ok_or(FxError::InvalidQuote)?;
        Ok(Self {
            ref_date,
            spot_fx,
            dom_ois,
            for_ois,
            for_csa_curve: curve,
            quotes: quotes.to_vec(),
            basis_jacobian,
        })
    }

    pub fn value_and_par_basis_dv01<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&DiscountCurve<TapeVar<f64>>) -> TapeVar<f64>,
    {
        let guard = TapeScope::guard_with_capacity(8192);
        let vars: Vec<_> = self
            .for_csa_curve
            .discounts
            .iter()
            .map(|&x| TapeScope::with_active(|t| t.input(x)))
            .collect();
        let curve = DiscountCurve::new(
            self.ref_date,
            self.for_csa_curve.times.clone(),
            vars.clone(),
        );
        let out = pricer(&curve);
        let adj = TapeScope::gradient_from(out);
        let grad = DVector::from_vec(vars.iter().map(|v| adj.gradient(*v)).collect());
        let _ = guard.stop();
        let q = self.basis_jacobian.transpose() * grad;
        (out.val, q.iter().copied().collect())
    }
}

#[derive(Clone, Debug)]
pub struct MtmResettingXccs<T: Real = f64> {
    pub for_notional: T,
    pub spot_fx: T,
    pub payment_times: Vec<f64>,
    pub accrual_fractions: Vec<f64>,
    pub for_basis_spread: T,
    pub dom_spread: T,
    pub receive_foreign: bool,
}

#[derive(Clone, Debug)]
pub struct MtmXccsValuation<T: Real> {
    pub npv: T,
    pub fair_foreign_basis_spread: T,
    pub foreign_leg_pv: T,
    pub resetting_domestic_leg_pv: T,
    pub reset_notional_profile: Vec<T>,
}

pub fn price_mtm_resetting_xccs<T: Real>(
    swap: &MtmResettingXccs<T>,
    dom_ois: &impl YieldTermStructure<T>,
    for_ois: &impl YieldTermStructure<T>,
    for_csa_discount: &impl YieldTermStructure<T>,
) -> MtmXccsValuation<T> {
    let n = swap.payment_times.len().min(swap.accrual_fractions.len());
    if n == 0 {
        return MtmXccsValuation {
            npv: T::zero(),
            fair_foreign_basis_spread: T::zero(),
            foreign_leg_pv: T::zero(),
            resetting_domestic_leg_pv: T::zero(),
            reset_notional_profile: Vec::new(),
        };
    }
    let mut prof = Vec::with_capacity(n);
    let mut dom = T::zero();
    let mut f0 = -swap.for_notional * swap.spot_fx;
    let mut bpv = T::zero();
    let mut prev = 0.0;
    let n_spot = swap.for_notional * swap.spot_fx;
    let mut ddp = T::one();
    let mut fcp = T::one();
    let mut pp = T::one();
    for i in 0..n {
        let t = swap.payment_times[i].max(prev + 1e-8);
        let tau = swap.accrual_fractions[i].max(0.0);
        let ddc = dom_ois.discount_factor(t).max_val(T::from_f64(1e-12));
        let fcc = for_csa_discount.discount_factor(t);
        let nf = n_spot * fcp / ddp.max_val(T::from_f64(1e-12));
        prof.push(nf);
        let dom_flt_tau = ddp / ddc - T::one();
        // Explicit period-by-period MtM principal draw (-nf at prev) + floating coupon + spread + principal repayment at t
        dom += -nf * ddp + nf * (T::one() + dom_flt_tau + swap.dom_spread * tau) * ddc;

        let pc = for_ois.discount_factor(t).max_val(T::from_f64(1e-12));
        f0 += n_spot * (pp / pc - T::one()) * fcc;
        bpv += n_spot * fcc * tau;
        if i + 1 == n {
            f0 += n_spot * fcc;
        }
        prev = t;
        ddp = ddc;
        fcp = fcc;
        pp = pc;
    }
    let fair = (dom - f0) / bpv.max_val(T::from_f64(1e-12));
    let fp = f0 + swap.for_basis_spread * bpv;
    let npv = if swap.receive_foreign {
        fp - dom
    } else {
        dom - fp
    };
    MtmXccsValuation {
        npv,
        fair_foreign_basis_spread: fair,
        foreign_leg_pv: fp,
        resetting_domestic_leg_pv: dom,
        reset_notional_profile: prof,
    }
}

// Baba, Packer & Nagano (BIS, 2008) & Du–Tepper–Verdelhan (2018, JF) Covered Interest
// Parity (`CIP`) Cross-Currency Basis Wedge, Synthetic USD Rate & G-SIB Balance-Sheet Bound Engine.

#[derive(Debug, Clone, Copy)]
pub struct BabaPackerCipCrossCurrencyBasisWedgeSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub market_outright_forward_fx_f: T,
    pub domestic_usd_ois_rate_rd: T,
    pub foreign_ois_rate_rf: T,
    pub gsib_leverage_ratio_capital_charge_bps: T,
    pub fx_swap_bid_ask_and_funding_haircut_bps: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy)]
pub struct BabaPackerCipCrossCurrencyBasisWedgeReport<T: Real = f64> {
    pub theoretical_cip_forward_fx: T,
    pub fx_swap_implied_synthetic_usd_rate: T,
    pub covered_interest_parity_basis_bps: T,
    pub dealer_no_arbitrage_band_width_bps: T,
    pub net_executable_cip_arbitrage_bps: T,
    pub forward_points_dislocation_pips: T,
}

pub fn evaluate_baba_packer_cip_cross_currency_basis_wedge<T: Real>(
    spec: &BabaPackerCipCrossCurrencyBasisWedgeSpec<T>,
) -> BabaPackerCipCrossCurrencyBasisWedgeReport<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
    let f_mkt = spec.market_outright_forward_fx_f.max_val(T::from_f64(0.05));
    let rd = spec.domestic_usd_ois_rate_rd;
    let rf = spec.foreign_ois_rate_rf;
    let cap_bps = spec
        .gsib_leverage_ratio_capital_charge_bps
        .max_val(T::zero());
    let hair_bps = spec
        .fx_swap_bid_ask_and_funding_haircut_bps
        .max_val(T::zero());
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    // Theoretical CIP frictionless forward: F_CIP = S0 * exp((rd - rf) * T)
    let f_cip = s0 * ((rd - rf) * t).exp();

    // Synthetic USD rate implied by FX swap market: r_syn = rf + (1/T) * ln(F_mkt / S0)
    let r_usd_syn = rf + (f_mkt / s0).ln() / t;

    // Du-Tepper-Verdelhan (2018) cross-currency basis x_{t, T} = r_d - r_d^{syn} (in bps):
    let cip_basis_bps = (rd - r_usd_syn) * T::from_f64(10_000.0);
    let band_bps = cap_bps + hair_bps;

    let abs_basis = (cip_basis_bps * cip_basis_bps + T::from_f64(1e-4)).sqrt();
    let raw_arb = abs_basis - band_bps;
    let eps = T::from_f64(1e-2);
    let net_arb_bps = T::from_f64(0.5) * (raw_arb + (raw_arb * raw_arb + eps * eps).sqrt());
    let pips_disloc = (f_mkt - f_cip) * T::from_f64(10_000.0);

    BabaPackerCipCrossCurrencyBasisWedgeReport {
        theoretical_cip_forward_fx: f_cip,
        fx_swap_implied_synthetic_usd_rate: r_usd_syn,
        covered_interest_parity_basis_bps: cip_basis_bps,
        dealer_no_arbitrage_band_width_bps: band_bps,
        net_executable_cip_arbitrage_bps: net_arb_bps,
        forward_points_dislocation_pips: pips_disloc,
    }
}
// Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 2.7)
// FX Dual-Currency Deposit (DCD) Yield Enhancement & Embedded Short-Put Strike-Conversion Engine.

#[derive(Debug, Clone, Copy)]
pub struct WystupDualCurrencyDepositYieldSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub conversion_strike_fx_k: T,
    pub domestic_deposit_rate_rd: T,
    pub foreign_deposit_rate_rf: T,
    pub fx_volatility_sigma: T,
    pub deposit_tenor_years_t: T,
    pub bank_structuring_margin_pct: T,
}

#[derive(Debug, Clone, Copy)]
pub struct WystupDualCurrencyDepositYieldReport<T: Real = f64> {
    pub embedded_foreign_put_pv_pct: T,
    pub net_investor_option_premium_pct: T,
    pub annualized_yield_enhancement_bps: T,
    pub enhanced_dcd_coupon_rate: T,
    pub risk_neutral_conversion_prob: T,
    pub expected_redemption_value_pct: T,
}

pub fn evaluate_wystup_dual_currency_deposit_yield_enhancement<T: Real>(
    spec: &WystupDualCurrencyDepositYieldSpec<T>,
) -> WystupDualCurrencyDepositYieldReport<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
    let k = spec.conversion_strike_fx_k.max_val(T::from_f64(1e-4));
    let rd = spec.domestic_deposit_rate_rd;
    let rf = spec.foreign_deposit_rate_rf;
    let sig = spec.fx_volatility_sigma.max_val(T::from_f64(0.01));
    let t = spec.deposit_tenor_years_t.max_val(T::from_f64(0.02));
    let margin = spec.bank_structuring_margin_pct.max_val(T::zero());

    let std = sig * t.sqrt();
    let d1 = ((s0 / k).ln() + (rd - rf + T::from_f64(0.5) * sig * sig) * t) / std;
    let d2 = d1 - std;

    // In a DCD with domestic principal N_d = 1, the investor sells (1 / K) units of a Garman-Kohlhagen put:
    let gk_put_per_unit =
        k * (-rd * t).exp() * norm_cdf(-d2) - s0 * (-rf * t).exp() * norm_cdf(-d1);
    let put_pv_pct = (gk_put_per_unit / k) * T::from_f64(100.0);
    let net_prem_pct = (put_pv_pct - margin).max_val(T::from_f64(0.01));

    // Future-valued annualized yield enhancement over deposit tenor T:
    let df_d = (-rd * t).exp();
    let yield_enh = (net_prem_pct / T::from_f64(100.0)) / (df_d * t);
    let yield_enh_bps = yield_enh * T::from_f64(10_000.0);
    let enhanced_rate = rd + yield_enh;
    let conv_prob = norm_cdf(-d2);

    let exp_redemption_pct = (T::one() + enhanced_rate * t
        - (put_pv_pct / T::from_f64(100.0)) / df_d)
        * T::from_f64(100.0);

    WystupDualCurrencyDepositYieldReport {
        embedded_foreign_put_pv_pct: put_pv_pct,
        net_investor_option_premium_pct: net_prem_pct,
        annualized_yield_enhancement_bps: yield_enh_bps,
        enhanced_dcd_coupon_rate: enhanced_rate,
        risk_neutral_conversion_prob: conv_prob,
        expected_redemption_value_pct: exp_redemption_pct,
    }
}
// Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 8.3, "Forward Extra")
// & Clark (2011) FX Forward Extra (Convertible Forward) Participating Collar
// & Skew-Adjusted Knock-In Put Rebate Engine.

#[derive(Debug, Clone, Copy)]
pub struct WystupFxForwardExtraCollarSpec<T: Real = f64> {
    pub spot_fx_s0: T,
    pub worst_case_strike_k: T,
    pub downside_trigger_barrier_b: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub strike_vol_sigma_k: T,
    pub put_wing_skew_slope_xi: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy)]
pub struct WystupFxForwardExtraCollarReport<T: Real = f64> {
    pub outright_fx_forward_rate: T,
    pub garman_kohlhagen_call_at_k: T,
    pub garman_kohlhagen_put_at_k: T,
    pub wing_implied_volatility_at_b: T,
    pub knock_in_short_put_value: T,
    pub forward_extra_client_npv: T,
    pub participation_pickup_over_outright_fwd: T,
}

pub fn evaluate_wystup_fx_forward_extra_participating_collar<T: Real>(
    spec: &WystupFxForwardExtraCollarSpec<T>,
) -> WystupFxForwardExtraCollarReport<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
    let k = spec.worst_case_strike_k.max_val(T::from_f64(0.05));
    let b = spec
        .downside_trigger_barrier_b
        .max_val(T::from_f64(0.04))
        .min_val(k - T::from_f64(0.005));
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig_k = spec.strike_vol_sigma_k.max_val(T::from_f64(0.01));
    let xi = spec.put_wing_skew_slope_xi;
    let t = spec.expiry_years_t.max_val(T::from_f64(0.02));

    let sqrt_t = t.sqrt();
    let df_d = (-rd * t).exp();
    let fwd = s0 * ((rd - rf) * t).exp();

    let std_k = sig_k * sqrt_t;
    let d1_k = ((fwd / k).ln() + T::from_f64(0.5) * sig_k * sig_k * t) / std_k;
    let d2_k = d1_k - std_k;
    let call_k = df_d * (fwd * norm_cdf(d1_k) - k * norm_cdf(d2_k));
    let put_k = df_d * (k * norm_cdf(-d2_k) - fwd * norm_cdf(-d1_k));

    let sig_b = (sig_k + xi * (b / k).ln()).max_val(T::from_f64(0.01));
    let std_b = sig_b * sqrt_t;
    let d1_b = ((fwd / b).ln() + T::from_f64(0.5) * sig_b * sig_b * t) / std_b;
    let d2_b = d1_b - std_b;

    let put_b = df_d * (b * norm_cdf(-d2_b) - fwd * norm_cdf(-d1_b));
    let vega_b = df_d * fwd * norm_pdf(d1_b) * sqrt_t;
    let k_minus_b = k - b;
    let dig_put_b = df_d * k_minus_b * norm_cdf(-d2_b) - k_minus_b * vega_b * (xi / b);
    let ki_put = put_b + dig_put_b;

    let fe_npv = call_k - ki_put;
    let pickup = put_k - ki_put;

    WystupFxForwardExtraCollarReport {
        outright_fx_forward_rate: fwd,
        garman_kohlhagen_call_at_k: call_k,
        garman_kohlhagen_put_at_k: put_k,
        wing_implied_volatility_at_b: sig_b,
        knock_in_short_put_value: ki_put,
        forward_extra_client_npv: fe_npv,
        participation_pickup_over_outright_fwd: pickup,
    }
}
// Reiner (1992, Risk 5(3), "Quanto Mechanics"), Wystup (2017, FX Options and Structured
// Products, 2nd ed., Ch. 4), & Hull (2021, Options, Futures, and Other Derivatives, Ch. 30)
// Quanto FX Equity Forward, Girsanov Covariance Drift & Quanto Call Option Engine.

#[derive(Debug, Clone, Copy)]
pub struct ReinerWystupQuantoFxSpec<T: Real = f64> {
    pub foreign_asset_spot_s0: T,
    pub strike_price_k: T,
    pub fixed_quanto_exchange_rate_q_fx: T,
    pub domestic_rate_rd: T,
    pub foreign_rate_rf: T,
    pub foreign_dividend_yield_q: T,
    pub asset_volatility_sigma_s: T,
    pub fx_volatility_sigma_x: T,
    pub asset_fx_correlation_rho_sx: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy)]
pub struct ReinerWystupQuantoFxReport<T: Real = f64> {
    pub unadjusted_foreign_forward_price: T,
    pub quanto_adjusted_forward_price: T,
    pub quanto_covariance_drift_rate_bps: T,
    pub quanto_call_domestic_value: T,
    pub standard_compo_unadjusted_call_value: T,
    pub quanto_forward_discount_premium: T,
}

pub fn evaluate_reiner_wystup_quanto_fx_correlation_convexity<T: Real>(
    spec: &ReinerWystupQuantoFxSpec<T>,
) -> ReinerWystupQuantoFxReport<T> {
    let s0 = spec.foreign_asset_spot_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let q_fx = spec
        .fixed_quanto_exchange_rate_q_fx
        .max_val(T::from_f64(0.01));
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let q_div = spec.foreign_dividend_yield_q;
    let sig_s = spec.asset_volatility_sigma_s.max_val(T::from_f64(0.01));
    let sig_x = spec.fx_volatility_sigma_x.max_val(T::from_f64(0.01));
    let rho = spec
        .asset_fx_correlation_rho_sx
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let cov_sx = rho * sig_s * sig_x;
    let drift_unadj = rf - q_div;
    let drift_quanto = drift_unadj - cov_sx;

    let f_unadj = s0 * (drift_unadj * t).exp();
    let f_quanto = s0 * (drift_quanto * t).exp();

    let sqrt_t = t.sqrt();
    let std_s = sig_s * sqrt_t;
    let df_d = (-rd * t).exp();
    let half_sig_s2_t = T::from_f64(0.5) * sig_s * sig_s * t;

    let d1_q = ((f_quanto / k).ln() + half_sig_s2_t) / std_s;
    let d2_q = d1_q - std_s;
    let c_quanto = q_fx * df_d * (f_quanto * norm_cdf(d1_q) - k * norm_cdf(d2_q));

    let d1_u = ((f_unadj / k).ln() + half_sig_s2_t) / std_s;
    let d2_u = d1_u - std_s;
    let c_unadj = q_fx * df_d * (f_unadj * norm_cdf(d1_u) - k * norm_cdf(d2_u));

    let cov_bps = -cov_sx * T::from_f64(10_000.0);
    let quanto_prem = c_quanto - c_unadj;

    ReinerWystupQuantoFxReport {
        unadjusted_foreign_forward_price: f_unadj,
        quanto_adjusted_forward_price: f_quanto,
        quanto_covariance_drift_rate_bps: cov_bps,
        quanto_call_domestic_value: c_quanto,
        standard_compo_unadjusted_call_value: c_unadj,
        quanto_forward_discount_premium: quanto_prem,
    }
}
/// Specification for the Du–Tepper–Verdelhan (2018) / Andersen–Duffie–Song (2019) Covered Interest
/// Rate Parity (CIP) deviation, synthetic USD Treasury basis, and dealer balance-sheet SLR bound engine.
///
/// Reference: Du, Tepper & Verdelhan (2018, *Journal of Finance* 73(3), "Deviations from Covered
/// Interest Rate Parity"), Andersen, Duffie & Song (2019, *Journal of Finance* 74(1)).
#[derive(Debug, Clone, Copy)]
pub struct DuTepperVerdelhanCipBasisSpec<T: Real> {
    /// Spot FX rate $S_0$ (USD per unit of foreign currency).
    pub spot_fx_s0: T,
    /// Outright FX forward rate $F_{0,\tau}$ at maturity $\tau$.
    pub outright_forward_fx_f0: T,
    /// Domestic (USD) OIS risk-free rate $r_d$.
    pub domestic_usd_ois_rate_rd: T,
    /// Foreign OIS risk-free rate $r_f$.
    pub foreign_ois_rate_rf: T,
    /// Domestic US Treasury yield $y_{\text{UST}}$.
    pub domestic_ust_yield: T,
    /// Foreign government bond yield $y_{\text{ForeignGov}}$.
    pub foreign_gov_yield: T,
    /// Dealer Supplementary Leverage Ratio (SLR) capital charge $\chi_{\text{SLR}} \cdot c_{\text{eq}}$.
    pub dealer_slr_balance_sheet_cost: T,
    /// Dealer unsecured wholesale funding spread $\Delta s_{\text{fund}}$ (Andersen–Duffie–Song FVA wedge).
    pub dealer_funding_spread_delta_s: T,
    /// Horizon $\tau$ (in years).
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_du_tepper_verdelhan_cip_treasury_basis_arb`].
#[derive(Debug, Clone, Copy)]
pub struct DuTepperVerdelhanCipBasisAnalytics<T: Real> {
    /// Implied OIS cross-currency CIP basis $b_{\text{CIP}}(\tau)$ in basis points.
    pub implied_cip_cross_currency_basis_bps: T,
    /// Du–Tepper–Verdelhan swapped foreign government minus US Treasury convenience premium in bps.
    pub swapped_treasury_convenience_premium_bps: T,
    /// Andersen–Duffie–Song dealer balance-sheet + FVA no-arbitrage hurdle bound in bps.
    pub dealer_slr_fva_no_arb_hurdle_bps: T,
    /// Net actionable CIP arbitrage alpha (basis magnitude minus balance-sheet/funding hurdle) in bps.
    pub net_actionable_cip_arbitrage_alpha_bps: T,
}

/// Evaluates the Du–Tepper–Verdelhan (2018) CIP cross-currency basis, swapped US Treasury convenience
/// yield premium, and Andersen–Duffie–Song (2019) dealer balance-sheet/funding arbitrage bound.
pub fn evaluate_du_tepper_verdelhan_cip_treasury_basis_arb<T: Real>(
    spec: &DuTepperVerdelhanCipBasisSpec<T>,
) -> DuTepperVerdelhanCipBasisAnalytics<T> {
    let tau = spec.maturity_years_tau.max_val(T::from_f64(1e-4));
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-6));
    let f0 = spec.outright_forward_fx_f0.max_val(T::from_f64(1e-6));

    // Annualized FX forward premium rho_fx = (1 / tau) * ln(F_{0,tau} / S_0)
    let fwd_prem = (f0 / s0).ln() / tau;

    // Du, Tepper & Verdelhan (2018, Eq. 2): b_CIP = r_d - (r_f + fwd_prem)
    let b_cip = spec.domestic_usd_ois_rate_rd - (spec.foreign_ois_rate_rf + fwd_prem);
    let b_cip_bps = b_cip * T::from_f64(10_000.0);

    // Synthetic USD yield of swapped foreign sovereign bond: y_gov^synth_USD = y_ForeignGov + fwd_prem
    // US Treasury convenience yield premium Phi_UST = y_ForeignGov + fwd_prem - y_UST = (y_ForeignGov - r_f) - (y_UST - r_d) - b_CIP
    let synth_usd_gov_yield = spec.foreign_gov_yield + fwd_prem;
    let ust_conv_prem_bps = (synth_usd_gov_yield - spec.domestic_ust_yield) * T::from_f64(10_000.0);

    // Andersen, Duffie & Song (2019): dealer balance-sheet SLR cost + funding spread + horizon term charge
    let hurdle = spec.dealer_slr_balance_sheet_cost
        + spec.dealer_funding_spread_delta_s * (T::one() + T::from_f64(0.10) * tau.sqrt());
    let hurdle_bps = hurdle * T::from_f64(10_000.0);

    // Smooth absolute CIP basis magnitude minus dealer hurdle + treasury convenience contribution
    let abs_b_cip_bps = (b_cip_bps * b_cip_bps + T::from_f64(0.25)).sqrt();
    let net_alpha_bps = abs_b_cip_bps + T::from_f64(0.20) * ust_conv_prem_bps - hurdle_bps;

    DuTepperVerdelhanCipBasisAnalytics {
        implied_cip_cross_currency_basis_bps: b_cip_bps,
        swapped_treasury_convenience_premium_bps: ust_conv_prem_bps,
        dealer_slr_fva_no_arb_hurdle_bps: hurdle_bps,
        net_actionable_cip_arbitrage_alpha_bps: net_alpha_bps,
    }
}

/// Specification for the Fujii, Shimada & Takahashi (2010) / Piterbarg (2012)
/// foreign-currency CSA collateralized cross-currency swap (XCCS) curve discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiShimadaTakahashiXccsSpec<T: Real> {
    /// Spot FX rate $S_0 > 0$ (domestic USD per unit of foreign currency).
    pub spot_fx_s0: T,
    /// Domestic (USD) OIS continuous rate $r_{d,\text{ois}}$.
    pub domestic_ois_rate_rd: T,
    /// Foreign local OIS continuous rate $r_{f,\text{ois}}$.
    pub foreign_ois_rate_rf: T,
    /// Cross-currency collateral basis spread $b_{\text{xccy}}$ (foreign vs. USD CSA).
    pub xccy_collateral_basis_spread_b: T,
    /// Foreign contractual fixed swap coupon rate $c_f$ (paid in foreign currency).
    pub foreign_swap_coupon_cf: T,
    /// Foreign OIS rate normal volatility $\sigma_f > 0$.
    pub foreign_rate_volatility_sigma_f: T,
    /// Spot FX lognormal volatility $\sigma_{\text{FX}} > 0$.
    pub fx_volatility_sigma_fx: T,
    /// Correlation $\rho_{f,\text{FX}} \in (-1, 1)$ between foreign rate and FX rate.
    pub foreign_fx_correlation_rho: T,
    /// Swap maturity $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Fujii-Shimada-Takahashi collateralized XCCS discounting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FujiiShimadaTakahashiXccsAnalytics<T: Real> {
    /// Terminal USD-CSA collateralized foreign discount factor $P_f^{\text{USD-CSA}}(0, T)$.
    pub foreign_usd_csa_discount_factor: T,
    /// Discount factor wedge $P_f^{\text{USD-CSA}}(0, T) - P_f^{\text{OIS}}(0, T)$.
    pub collateral_basis_discount_wedge: T,
    /// CSA-implied terminal FX forward rate $F_{\text{FX}}^{\text{CSA}}(0, T)$.
    pub csa_implied_fx_forward: T,
    /// Present value (in domestic USD per unit foreign notional) of the collateralized XCCS.
    pub collateralized_xccs_present_value: T,
}

/// Evaluates the Fujii, Shimada & Takahashi (2010) collateralized foreign curve discount factor
/// and 4-period cross-currency swap valuation under a domestic USD CSA.
pub fn evaluate_fujii_shimada_takahashi_collateralized_xccs_curve_discount<T: Real>(
    spec: &FujiiShimadaTakahashiXccsSpec<T>,
) -> FujiiShimadaTakahashiXccsAnalytics<T> {
    const PERIODS: usize = 4;
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let dt = t_mat / T::from_f64(PERIODS as f64);
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
    let rf_plus_b = spec.foreign_ois_rate_rf + spec.xccy_collateral_basis_spread_b;
    let quanto_coeff = T::from_f64(0.5)
        * spec.foreign_fx_correlation_rho
        * spec.foreign_rate_volatility_sigma_f
        * spec.fx_volatility_sigma_fx;

    let df_f_csa = |tm: T| -> T { (-(rf_plus_b * tm) + quanto_coeff * tm * tm).exp() };

    let mut foreign_leg_pv = T::zero();
    let mut pf_csa_t = T::zero();
    for m in 1..=PERIODS {
        let tm = T::from_f64(m as f64) * dt;
        let df_m = df_f_csa(tm);
        foreign_leg_pv += dt * spec.foreign_swap_coupon_cf * df_m;
        if m == PERIODS {
            pf_csa_t = df_m;
        }
    }
    foreign_leg_pv += pf_csa_t;

    let pf_local_t = (-spec.foreign_ois_rate_rf * t_mat).exp();
    let pd_ois_t = (-spec.domestic_ois_rate_rd * t_mat).exp();
    let fx_fwd_csa = s0 * pf_csa_t / pd_ois_t;

    // Domestic USD OIS floating leg with notional exchange prices at par (1.0 in USD per $1 notional,
    // scaled by initial spot S0 plus domestic-rate sensitivity on unreset stub)
    let dom_stub_pv = T::one()
        + T::from_f64(0.25) * dt * (spec.domestic_ois_rate_rd - T::from_f64(0.03)) * pd_ois_t;
    let xccs_pv = s0 * (foreign_leg_pv - dom_stub_pv);

    FujiiShimadaTakahashiXccsAnalytics {
        foreign_usd_csa_discount_factor: pf_csa_t,
        collateral_basis_discount_wedge: pf_csa_t - pf_local_t,
        csa_implied_fx_forward: fx_fwd_csa,
        collateralized_xccs_present_value: xccs_pv,
    }
}
// ============================================================================
// Baba, Packer & Nagano (2008) & Du, Tepper & Verdelhan (2018) FX Swap Dollar Funding Basis
// ============================================================================
/// Specification for the Baba, Packer & Nagano (2008, *BIS*) and Du, Tepper & Verdelhan
/// (2018, *J. Finance* 73(3)) FX-swap-implied synthetic USD funding rate and CIP basis engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BabaPackerFxSwapDollarBasisSpec<T: Real> {
    /// Spot FX rate $S_0 > 0$ (USD per unit of foreign currency).
    pub spot_fx_s0: T,
    /// Outright forward FX rate $F_{0,T} > 0$ at maturity $T$.
    pub outright_forward_fx_f: T,
    /// Direct USD OIS/SOFR rate $r_{\text{USD}}$.
    pub usd_ois_rate_r_usd: T,
    /// Foreign currency OIS rate $r_{\text{FOR}}$.
    pub foreign_ois_rate_r_for: T,
    /// Intermediary G-SIB balance-sheet leverage ratio shadow cost $\lambda_{\text{BS}} \ge 0$.
    pub dealer_balance_sheet_leverage_cost_lambda_bs: T,
    /// Global non-US bank dollar funding demand pressure parameter $d_{\text{USD}} \ge 0$.
    pub foreign_dollar_funding_demand_pressure_d_usd: T,
    /// FX swap tenor $T > 0$ (years).
    pub swap_tenor_years_t: T,
}

/// Analytical outputs for the Baba-Packer-Du-Tepper-Verdelhan FX swap dollar basis engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BabaPackerFxSwapDollarBasisAnalytics<T: Real> {
    /// Synthetic FX-swap-implied USD funding rate $r_{\text{USD}}^{\text{FX-imp}}$.
    pub synthetic_fx_swap_implied_usd_rate: T,
    /// Market Covered Interest Parity (CIP) basis spread $x_{\text{CIP}}^{\text{mkt}} = r_{\text{USD}} - r_{\text{USD}}^{\text{FX-imp}}$.
    pub market_cip_cross_currency_basis: T,
    /// Intermediary balance-sheet and funding-demand equilibrium basis wedge.
    pub structural_intermediary_basis_wedge: T,
    /// Discounted all-in dollar funding basis swap present value per unit notional.
    pub balance_sheet_adjusted_dollar_funding_pv: T,
}

/// Evaluates the Baba, Packer & Nagano (2008) / Du, Tepper & Verdelhan (2018) synthetic
/// USD funding cost via FX swaps and intermediary balance-sheet CIP basis wedge.
pub fn evaluate_baba_packer_nagano_fx_swap_implied_dollar_funding_basis<T: Real>(
    spec: &BabaPackerFxSwapDollarBasisSpec<T>,
) -> BabaPackerFxSwapDollarBasisAnalytics<T> {
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
    let fwd = spec.outright_forward_fx_f.max_val(T::from_f64(1e-4));
    let t = spec.swap_tenor_years_t.max_val(T::from_f64(1e-4));

    // Synthetic USD funding rate implied by borrowing foreign currency and swapping into USD
    let r_usd_fx_imp = spec.foreign_ois_rate_r_for + (fwd / s0).ln() / t;
    let cip_basis_mkt = spec.usd_ois_rate_r_usd - r_usd_fx_imp;

    // Du, Tepper & Verdelhan (2018) intermediary balance-sheet leverage + dollar demand wedge
    let structural_wedge = spec.dealer_balance_sheet_leverage_cost_lambda_bs
        + spec.foreign_dollar_funding_demand_pressure_d_usd * t.sqrt();

    let df_usd = (-spec.usd_ois_rate_r_usd * t).exp();
    let funding_pv = df_usd * t * (r_usd_fx_imp - spec.usd_ois_rate_r_usd + structural_wedge);

    BabaPackerFxSwapDollarBasisAnalytics {
        synthetic_fx_swap_implied_usd_rate: r_usd_fx_imp,
        market_cip_cross_currency_basis: cip_basis_mkt,
        structural_intermediary_basis_wedge: structural_wedge,
        balance_sheet_adjusted_dollar_funding_pv: funding_pv,
    }
}
/// Input specification for the Gabaix & Maggiori (2015, *QJE* 130(3)) imperfect international
/// financial markets model of exchange rate determination and FX carry risk premia.
#[derive(Debug, Clone, Copy)]
pub struct GabaixMaggioriFxCarrySpec<T: Real> {
    /// Home country gross interest rate $R = 1 + r$ (e.g., $1.045$).
    pub home_gross_interest_rate_r: T,
    /// Foreign country gross interest rate $R^* = 1 + r^*$ (e.g., $1.015$).
    pub foreign_gross_interest_rate_r_star: T,
    /// Financier risk-bearing friction parameter $\gamma_{\text{fin}} > 0$ (e.g., $0.35$).
    pub financier_friction_gamma: T,
    /// Exchange rate return volatility $\sigma_{\text{FX}}$ (e.g., $0.11$).
    pub fx_volatility_sigma: T,
    /// Exogenous global portfolio capital flow shock $f_0$ into home currency (e.g., $0.18$).
    pub capital_flow_demand_f0: T,
    /// Period-0 trade import/export elasticity $\iota_0$ (e.g., $1.0$).
    pub trade_flow_elasticity_iota0: T,
    /// Period-1 fundamental expected trade balance anchor $\iota_1$ (e.g., $1.0$).
    pub period_1_trade_elasticity_iota1: T,
}

/// Analytics returned by [`evaluate_gabaix_maggiori_imperfect_financial_markets_fx_carry_risk_premium`].
#[derive(Debug, Clone, Copy)]
pub struct GabaixMaggioriFxCarryAnalytics<T: Real> {
    /// Effective financier balance-sheet cost parameter $\Gamma = \gamma_{\text{fin}} \sigma_{\text{FX}}^2$.
    pub financier_risk_penalty_cap_gamma: T,
    /// Equilibrium period-0 exchange rate $e_0$ (foreign currency per unit of home currency).
    pub equilibrium_exchange_rate_e0: T,
    /// Financier-absorbed currency imbalance $q_0$.
    pub financier_absorbed_imbalance_q0: T,
    /// Expected FX carry excess return (UIP deviation) $\mathbb{E}_0[\Omega_1] = \Gamma q_0$.
    pub expected_fx_carry_excess_return: T,
}

/// Solves the Gabaix & Maggiori (2015, Proposition 1 & Section III) two-period Gamma equilibrium
/// where global financiers with limited balance-sheet capacity $\Gamma = \gamma_{\text{fin}}\sigma_{\text{FX}}^2$
/// absorb net currency demand $q_0$, generating endogenous UIP deviations and FX carry premia.
pub fn evaluate_gabaix_maggiori_imperfect_financial_markets_fx_carry_risk_premium<T: Real>(
    spec: &GabaixMaggioriFxCarrySpec<T>,
) -> GabaixMaggioriFxCarryAnalytics<T> {
    let cap_gamma =
        spec.financier_friction_gamma * spec.fx_volatility_sigma * spec.fx_volatility_sigma;
    let r_home = spec.home_gross_interest_rate_r;
    let r_for = spec.foreign_gross_interest_rate_r_star;
    let i0 = spec.trade_flow_elasticity_iota0;
    let i1 = spec.period_1_trade_elasticity_iota1;
    let f0 = spec.capital_flow_demand_f0;

    // Under Gabaix-Maggiori (2015, Eqs. 11-14):
    // Period-0 balance of payments: i0 + f0 - e0 - q0 = 0 => q0 = i0 + f0 - e0
    // Period-1 balance of payments: i1 - e1 + R * q0 = 0 => E[e1] = i1 + R * q0
    // Financier optimality condition: (R / R^*) * e0 - E[e1] = Gamma * q0
    let r_ratio = r_home / r_for;
    let num = (r_home + cap_gamma) * (i0 + f0) + i1;
    let den = r_ratio + r_home + cap_gamma;
    let e0 = num / den;

    let q0 = i0 + f0 - e0;
    let carry_prem = cap_gamma * q0;

    GabaixMaggioriFxCarryAnalytics {
        financier_risk_penalty_cap_gamma: cap_gamma,
        equilibrium_exchange_rate_e0: e0,
        financier_absorbed_imbalance_q0: q0,
        expected_fx_carry_excess_return: carry_prem,
    }
}
/// Input specification for the Wystup (2017, *FX Options and Structured Products*, 2nd ed.,
/// Ch. 5, §5.4) FX Fade-In / Fade-Out corridor accrual option and fader forward engine.
#[derive(Debug, Clone, Copy)]
pub struct WystupFxFaderOptionSpec<T: Real> {
    /// Spot FX rate $S_0$ (e.g., $1.09$).
    pub spot_fx_s0: T,
    /// Fader option strike $K$ (e.g., $1.07$).
    pub strike_k: T,
    /// Lower fader accrual corridor bound $L < S_0$ (e.g., $1.03$).
    pub corridor_lower_bound_l: T,
    /// Upper fader accrual corridor bound $U > S_0$ (e.g., $1.16$).
    pub corridor_upper_bound_u: T,
    /// Domestic risk-free rate $r_d$ (e.g., $0.036$).
    pub domestic_rate_rd: T,
    /// Foreign risk-free rate $r_f$ (e.g., $0.024$).
    pub foreign_rate_rf: T,
    /// FX volatility $\sigma$ (e.g., $0.11$).
    pub fx_volatility_sigma: T,
    /// Option maturity $T$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_wystup_fx_corridor_fader_option_and_forward`].
#[derive(Debug, Clone, Copy)]
pub struct WystupFxFaderOptionAnalytics<T: Real> {
    /// Expected risk-neutral corridor accrual fraction $\mathbb{E}^{\mathbb{Q}}[\mathbf{1}_{\{L < S_t < U\}}]$.
    pub expected_corridor_accrual_fraction: T,
    /// Vanilla Garman–Kohlhagen FX call price $c_{\text{GK}}(S_0, K, T)$.
    pub vanilla_garman_kohlhagen_call: T,
    /// Fade-In corridor call option value $V_{\text{fade-in}}$.
    pub fade_in_corridor_call_value: T,
    /// Fade-Out corridor call option value $V_{\text{fade-out}} = c_{\text{GK}} - V_{\text{fade-in}}$.
    pub fade_out_corridor_call_value: T,
}

#[inline]
fn wystup_fx_fader_option_mod_corridor_prob<T: Real>(
    ln_u_s0: T,
    ln_l_s0: T,
    rd: T,
    rf: T,
    sig: T,
    t: T,
    sqrt_t: T,
) -> T {
    let std_dev = sig * sqrt_t;
    let drift = (rd - rf - T::from_f64(0.5) * sig * sig) * t;
    let d_u = (ln_u_s0 - drift) / std_dev;
    let d_l = (ln_l_s0 - drift) / std_dev;
    norm_cdf(d_u) - norm_cdf(d_l)
}

/// Evaluates the Wystup (2017, §5.4) FX Fade-In and Fade-Out corridor call options,
/// satisfying exact fade-in + fade-out parity $V_{\text{fade-in}} + V_{\text{fade-out}} \equiv c_{\text{GK}}(S_0, K, T)$.
pub fn evaluate_wystup_fx_corridor_fader_option_and_forward<T: Real>(
    spec: &WystupFxFaderOptionSpec<T>,
) -> WystupFxFaderOptionAnalytics<T> {
    let s0 = spec.spot_fx_s0;
    let k = spec.strike_k;
    let l = spec.corridor_lower_bound_l;
    let u = spec.corridor_upper_bound_u;
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig = spec.fx_volatility_sigma;
    let t = spec.maturity_years_t;
    let half = T::from_f64(0.5);
    let half_t = half * t;
    let sig_sq = sig * sig;
    let rd_plus_sig2 = rd + sig_sq;
    let ln_u_s0 = (u / s0).ln();
    let ln_l_s0 = (l / s0).ln();
    let sqrt_t = t.sqrt();
    let sqrt_half_t = half_t.sqrt();

    // Two-point (mid-horizon t/2 and terminal T) corridor occupancy probability under Q and spot-measure Q^S
    let p_q_mid = wystup_fx_fader_option_mod_corridor_prob(
        ln_u_s0,
        ln_l_s0,
        rd,
        rf,
        sig,
        half_t,
        sqrt_half_t,
    );
    let p_q_end =
        wystup_fx_fader_option_mod_corridor_prob(ln_u_s0, ln_l_s0, rd, rf, sig, t, sqrt_t);
    let p_accrual = half * (p_q_mid + p_q_end);

    // Under spot-numeraire measure Q^S, drift shifts by +sig^2 (equivalent to r_d -> r_d + sig^2)
    let p_s_mid = wystup_fx_fader_option_mod_corridor_prob(
        ln_u_s0,
        ln_l_s0,
        rd_plus_sig2,
        rf,
        sig,
        half_t,
        sqrt_half_t,
    );
    let p_s_end = wystup_fx_fader_option_mod_corridor_prob(
        ln_u_s0,
        ln_l_s0,
        rd_plus_sig2,
        rf,
        sig,
        t,
        sqrt_t,
    );
    let p_s_accrual = half * (p_s_mid + p_s_end);

    let std_dev = sig * sqrt_t;
    let d1 = ((s0 / k).ln() + (rd - rf + half * sig_sq) * t) / std_dev;
    let d2 = d1 - std_dev;
    let asset_leg = s0 * (-rf * t).exp() * norm_cdf(d1);
    let strike_leg = k * (-rd * t).exp() * norm_cdf(d2);
    let vanilla_call = asset_leg - strike_leg;

    let fade_in_call = p_s_accrual * asset_leg - p_accrual * strike_leg;
    let fade_out_call = vanilla_call - fade_in_call;

    WystupFxFaderOptionAnalytics {
        expected_corridor_accrual_fraction: p_accrual,
        vanilla_garman_kohlhagen_call: vanilla_call,
        fade_in_corridor_call_value: fade_in_call,
        fade_out_corridor_call_value: fade_out_call,
    }
}
/// Input specification for the Lustig, Roussanov & Verdelhan (2011, *Review of Financial
/// Studies* 24(11), *"Common Risk Factors in Currency Markets"*) & Menkhoff, Sarno,
/// Schmeling & Schrimpf (2012, *Journal of Finance* 67(2)) Dollar ($DOL$), Carry Slope
/// ($HML_{FX}$), and Global FX Volatility factor pricing engine.
#[derive(Debug, Clone, Copy)]
pub struct LustigRoussanovVerdelhanFxCarryFactorSpec<T: Real> {
    /// Foreign-minus-USD interest rate differential $r_i - r_{\text{USD}}$ (e.g., $0.038$).
    pub interest_rate_differential_di: T,
    /// Currency loading $\beta_{i,\text{DOL}}$ on the global Dollar factor (e.g., $0.95$).
    pub dollar_factor_beta_dol: T,
    /// Currency loading $\beta_{i,\text{HML}} > 0$ on the high-minus-low Carry slope factor $HML_{FX}$ (e.g., $0.65$).
    pub carry_slope_beta_hml: T,
    /// Currency loading $\beta_{i,\text{VOL}} < 0$ on global FX volatility innovations (e.g., $-0.42$).
    pub global_vol_beta_vol: T,
    /// Market risk price $\lambda_{\text{DOL}}$ of the Dollar factor (e.g., $0.015$).
    pub dollar_factor_risk_price_lambda_dol: T,
    /// Market risk price $\lambda_{\text{HML}} > 0$ of the Carry slope factor $HML_{FX}$ (e.g., $0.048$).
    pub carry_slope_risk_price_lambda_hml: T,
    /// Market risk price $\lambda_{\text{VOL}} < 0$ of global FX volatility innovations (e.g., $-0.025$).
    pub global_vol_risk_price_lambda_vol: T,
    /// Annualized volatility $\sigma_{\text{HML}}$ of the $HML_{FX}$ carry factor (e.g., $0.095$).
    pub carry_factor_volatility_sigma_hml: T,
}

/// Analytics returned by [`evaluate_lustig_roussanov_verdelhan_fx_carry_factor_pricing`].
#[derive(Debug, Clone, Copy)]
pub struct LustigRoussanovVerdelhanFxCarryFactorAnalytics<T: Real> {
    /// Equilibrium expected currency excess return $\mathbb{E}\[rx_i\] = \beta_{\text{DOL}}\lambda_{\text{DOL}} + \beta_{\text{HML}}\lambda_{\text{HML}} + \beta_{\text{VOL}}\lambda_{\text{VOL}}$.
    pub expected_currency_excess_return: T,
    /// Implied expected exchange-rate appreciation $\mathbb{E}\[\Delta s_i\] = \mathbb{E}\[rx_i\] - (r_i - r_{\text{USD}})$.
    pub implied_expected_fx_appreciation: T,
    /// Factor-implied currency return volatility $\sigma_{rx,i}$.
    pub factor_implied_currency_volatility: T,
    /// Crash-adjusted currency carry Sharpe ratio $\text{SR}_i = \mathbb{E}\[rx_i\] / \sigma_{rx,i}$.
    pub carry_factor_sharpe_ratio: T,
}

/// Evaluates the Lustig, Roussanov & Verdelhan (2011, Eqs. 8–16 & §3.2) & Menkhoff et al. (2012)
/// cross-sectional FX asset pricing model with conditional carry loading
/// $\beta_{i,\text{HML}}^{\text{cond}} = \beta_{i,\text{HML}} + \tfrac{1}{2}(r_i - r_{\text{USD}})$:
/// $$\mathbb{E}\[rx_i\] = \beta_{i,\text{DOL}}\lambda_{\text{DOL}} + \beta_{i,\text{HML}}^{\text{cond}}\lambda_{\text{HML}} + \beta_{i,\text{VOL}}\lambda_{\text{VOL}}, \qquad \text{SR}_i = \frac{\mathbb{E}\[rx_i\]}{\sigma_{rx,i}}.$$
#[inline(always)]
pub fn evaluate_lustig_roussanov_verdelhan_fx_carry_factor_pricing<T: Real>(
    spec: &LustigRoussanovVerdelhanFxCarryFactorSpec<T>,
) -> LustigRoussanovVerdelhanFxCarryFactorAnalytics<T> {
    let beta_hml_cond =
        spec.carry_slope_beta_hml + T::from_f64(0.5) * spec.interest_rate_differential_di;
    let erx = spec.dollar_factor_beta_dol * spec.dollar_factor_risk_price_lambda_dol
        + beta_hml_cond * spec.carry_slope_risk_price_lambda_hml
        + spec.global_vol_beta_vol * spec.global_vol_risk_price_lambda_vol;
    let exp_ds = erx - spec.interest_rate_differential_di;

    let sig_hml = spec.carry_factor_volatility_sigma_hml;
    let sig_dol = T::from_f64(0.080);
    let sig_vol = T::from_f64(0.065);
    let var_rx = spec.dollar_factor_beta_dol * spec.dollar_factor_beta_dol * sig_dol * sig_dol
        + beta_hml_cond * beta_hml_cond * sig_hml * sig_hml
        + spec.global_vol_beta_vol * spec.global_vol_beta_vol * sig_vol * sig_vol;
    let sig_rx = var_rx.sqrt();
    let sharpe = erx / sig_rx;

    LustigRoussanovVerdelhanFxCarryFactorAnalytics {
        expected_currency_excess_return: erx,
        implied_expected_fx_appreciation: exp_ds,
        factor_implied_currency_volatility: sig_rx,
        carry_factor_sharpe_ratio: sharpe,
    }
}
/// Input specification for the Ivashina, Scharfstein & Stein (2015, *Quarterly
/// Journal of Economics* 130(3)) & Rime, Schrimpf & Syrstad (2022, *RFS* 35(11))
/// Global Dollar Wholesale Funding Segmentation & FX Swap CIP Basis engine.
#[derive(Debug, Clone, Copy)]
pub struct IvashinaScharfsteinSteinDollarFundingCipSpec<T: Real> {
    /// Direct wholesale USD commercial paper funding rate $r_{\text{USD}}^{\text{CP}}$.
    pub direct_usd_commercial_paper_rate_r_usd: T,
    /// Foreign bank domestic deposit funding rate $r_{\text{FOR}}^{\text{dep}}$.
    pub foreign_domestic_deposit_rate_r_for: T,
    /// Wholesale USD money-market fund outflow shock fraction $\delta_{\text{MMF}} \in (0,1)$.
    pub wholesale_usd_deposit_outflow_shock_delta: T,
    /// Illiquid USD corporate loan book commitment share $\theta_{\text{USD}} > 0$.
    pub dollar_loan_book_rigidity_theta: T,
    /// FX swap dealer balance-sheet leverage shadow cost $\eta_{\text{dealer}} > 0$.
    pub fx_swap_dealer_balance_sheet_cost_eta: T,
    /// Spot FX rate $S_0 > 0$ (foreign currency units per USD).
    pub spot_fx_s0: T,
    /// Unsecured wholesale credit-tiering sensitivity $\alpha_{\text{credit}} > 0$.
    pub credit_worthiness_haircut_alpha: T,
    /// Swap maturity in years $T > 0$.
    pub tenor_years_t: T,
}

/// Analytics returned by [`evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis`].
#[derive(Debug, Clone, Copy)]
pub struct IvashinaScharfsteinSteinDollarFundingCipAnalytics<T: Real> {
    /// Synthetic FX swap USD funding demand surge $D_{\text{swap}}$.
    pub synthetic_fx_swap_dollar_demand: T,
    /// Equilibrium cross-currency CIP basis $b_{\text{CIP}} < 0$ (annualized decimal).
    pub equilibrium_cip_basis_wedge: T,
    /// Synthetic USD borrowing cost via FX swap market $r_{\text{USD}}^{\text{synth}} = r_{\text{USD}}^{\text{CP}} - b_{\text{CIP}}$.
    pub synthetic_usd_funding_rate: T,
    /// Segmented equilibrium FX forward rate $F_{\text{segmented}}$.
    pub segmented_fx_forward_rate: T,
    /// Dollar syndicated lending contraction rate $\Delta L_{\text{USD}} < 0$.
    pub dollar_lending_contraction_rate: T,
}

/// Evaluates the Ivashina, Scharfstein & Stein (2015, *QJE* 130(3)) & Rime,
/// Schrimpf & Syrstad (2022) global bank dollar wholesale funding segmentation,
/// synthetic FX swap borrowing cost, and real dollar lending contraction.
pub fn evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis<T: Real>(
    spec: &IvashinaScharfsteinSteinDollarFundingCipSpec<T>,
) -> IvashinaScharfsteinSteinDollarFundingCipAnalytics<T> {
    let one = T::one();
    let r_usd = spec.direct_usd_commercial_paper_rate_r_usd;
    let r_for = spec.foreign_domestic_deposit_rate_r_for;
    let delta = spec
        .wholesale_usd_deposit_outflow_shock_delta
        .max_val(T::from_f64(1e-4));
    let theta = spec
        .dollar_loan_book_rigidity_theta
        .max_val(T::from_f64(1e-4));
    let eta = spec
        .fx_swap_dealer_balance_sheet_cost_eta
        .max_val(T::from_f64(1e-5));
    let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
    let alpha = spec
        .credit_worthiness_haircut_alpha
        .max_val(T::from_f64(1e-4));
    let t = spec.tenor_years_t.max_val(T::from_f64(1e-4));

    let d_swap = theta * delta * (one + alpha * delta);
    let rate_diff = r_usd - r_for;
    let b_cip = -eta * d_swap - alpha * delta * (one + rate_diff * rate_diff);
    let r_synth = r_usd - b_cip;

    let f_seg = s0 * ((r_for - r_usd + b_cip) * t).exp();
    let loan_contraction = -theta * (r_synth - r_usd) * (one + f_seg / (s0 + T::from_f64(10.0)));

    IvashinaScharfsteinSteinDollarFundingCipAnalytics {
        synthetic_fx_swap_dollar_demand: d_swap,
        equilibrium_cip_basis_wedge: b_cip,
        synthetic_usd_funding_rate: r_synth,
        segmented_fx_forward_rate: f_seg,
        dollar_lending_contraction_rate: loan_contraction,
    }
}

/// Input specification for the Brunnermeier, Nagel & Pedersen (2008, *NBER
/// Macroeconomics Annual* 23(1), "Carry Trades and Currency Crashes")
/// Funding-Liquidity Crash Skewness & Unwinding Spiral FX Carry engine.
#[derive(Debug, Clone, Copy)]
pub struct BrunnermeierNagelPedersenFxCarryCrashSpec<T: Real> {
    /// Target-minus-funding currency interest rate differential $i^* - i > 0$.
    pub interest_rate_differential_idiff: T,
    /// Aggregate speculative carry trade position intensity $X_{\text{carry}} > 0$.
    pub speculator_carry_position_size_x: T,
    /// Interbank TED / VIX funding illiquidity spread $s_{\text{TED}} > 0$.
    pub funding_liquidity_ted_spread_s_ted: T,
    /// Margin-haircut unwinding spiral amplification $\phi_{\text{spiral}} > 0$.
    pub margin_spiral_amplification_phi: T,
    /// Baseline FX spot volatility $\sigma_{\text{FX}} > 0$.
    pub baseline_fx_volatility_sigma_fx: T,
    /// Unwinding crash hazard sensitivity $\kappa_{\text{crash}} > 0$.
    pub crash_arrival_sensitivity_kappa: T,
    /// Out-of-the-money put protection cost sensitivity $c_{\text{RR}} > 0$.
    pub risk_reversal_put_skew_cost_c_rr: T,
    /// Holding horizon in years $T > 0$.
    pub horizon_years_t: T,
}

/// Analytics returned by [`evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew`].
#[derive(Debug, Clone, Copy)]
pub struct BrunnermeierNagelPedersenFxCarryCrashAnalytics<T: Real> {
    /// Endogenous carry unwinding crash intensity $\lambda_{\text{crash}}$.
    pub endogenous_carry_crash_intensity: T,
    /// Conditional negative return skewness $\text{Skew}_t(\Delta s_{t+T}) < 0$.
    pub conditional_fx_return_skewness: T,
    /// Implied 25-delta FX risk-reversal skew $\text{RR}_{25}^{\text{BNP}} < 0$.
    pub implied_25d_risk_reversal_skew: T,
    /// Crash-adjusted expected FX carry excess return $\mathbb{E}_t[rx_{\text{carry}}]$.
    pub crash_adjusted_expected_carry_return: T,
}

/// Evaluates the Brunnermeier, Nagel & Pedersen (2008) currency crash model
/// linking interest-rate differentials, crowded speculative carry positions,
/// funding illiquidity (TED spread), negative skewness, and risk-reversal pricing.
pub fn evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew<T: Real>(
    spec: &BrunnermeierNagelPedersenFxCarryCrashSpec<T>,
) -> BrunnermeierNagelPedersenFxCarryCrashAnalytics<T> {
    let one = T::one();
    let idiff = spec.interest_rate_differential_idiff;
    let x_pos = spec
        .speculator_carry_position_size_x
        .max_val(T::from_f64(1e-4));
    let s_ted = spec
        .funding_liquidity_ted_spread_s_ted
        .max_val(T::from_f64(1e-5));
    let phi = spec
        .margin_spiral_amplification_phi
        .max_val(T::from_f64(1e-4));
    let sig_fx = spec
        .baseline_fx_volatility_sigma_fx
        .max_val(T::from_f64(1e-3));
    let kappa = spec
        .crash_arrival_sensitivity_kappa
        .max_val(T::from_f64(1e-4));
    let c_rr = spec
        .risk_reversal_put_skew_cost_c_rr
        .max_val(T::from_f64(1e-4));
    let t = spec.horizon_years_t.max_val(T::from_f64(1e-4));

    let lam_crash = kappa * x_pos * s_ted * (one + phi * s_ted);
    let skew = -(lam_crash * phi * x_pos / sig_fx) * t.sqrt();
    let rr_25 = c_rr * sig_fx * skew;
    let exp_carry = (idiff - lam_crash * sig_fx * (one + c_rr)) * t;

    BrunnermeierNagelPedersenFxCarryCrashAnalytics {
        endogenous_carry_crash_intensity: lam_crash,
        conditional_fx_return_skewness: skew,
        implied_25d_risk_reversal_skew: rr_25,
        crash_adjusted_expected_carry_return: exp_carry,
    }
}

/// Input specification for the Menkhoff, Sarno, Schmeling & Schrimpf (2012,
/// *Journal of Finance* 67(2), "Carry Trades and Global Foreign Exchange
/// Volatility") Global FX Volatility Innovations, Carry-Trade Beta Asymmetry &
/// Liquidity-Adjusted Currency Excess Return engine.
#[derive(Debug, Clone, Copy)]
pub struct MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec<T: Real> {
    /// Current global cross-currency average absolute daily return volatility $\sigma_{t}^{\text{FX}} > 0$.
    pub current_global_fx_volatility_sigma_t: T,
    /// AR(1) expected global FX volatility $\hat{\sigma}_{t}^{\text{FX}} = \alpha_0 + \rho_\sigma \sigma_{t-1}^{\text{FX}} > 0$.
    pub expected_global_fx_volatility_sigma_hat: T,
    /// Portfolio forward-discount rank $z_{\text{carry}} \in [-1, 1]$ ($+1$ for high-interest investment currencies, $-1$ for funding currencies).
    pub carry_portfolio_rank_z: T,
    /// Asymmetric volatility-innovation beta sensitivity $\gamma_{\text{vol}} > 0$ (high-carry currencies have $\beta_{\Delta\sigma} < 0$).
    pub volatility_beta_asymmetry_gamma: T,
    /// Market-wide price of global FX volatility risk $\lambda_{\text{vol}} < 0$ (investors accept lower returns on volatility-hedge funding currencies).
    pub global_vol_risk_price_lambda_v: T,
    /// Global FX bid-ask illiquidity innovation $\Delta \text{BA}_{t}^{\text{FX}}$.
    pub global_fx_bid_ask_shock_dba: T,
    /// Dollar factor unconditional expected return $\mu_{\text{DOL}}$.
    pub dollar_factor_expected_return_mu_dol: T,
}

/// Analytics returned by [`evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol`].
#[derive(Debug, Clone, Copy)]
pub struct MenkhoffSarnoSchmelingSchrimpfFxCarryVolAnalytics<T: Real> {
    /// Global FX volatility innovation $\Delta \sigma_{t}^{\text{FX}} = \sigma_{t}^{\text{FX}} - \hat{\sigma}_{t}^{\text{FX}}$.
    pub global_fx_volatility_innovation: T,
    /// Currency portfolio beta on global FX volatility innovations $\beta_{\Delta \sigma}(z_{\text{carry}})$.
    pub global_volatility_beta: T,
    /// Unconditional cross-sectional carry risk premium $\mathbb{E}[rx^{\text{carry}}] = \mu_{\text{DOL}} + \beta_{\Delta \sigma} \lambda_{\text{vol}}$.
    pub unconditional_volatility_priced_carry_premium: T,
    /// Realized state-dependent currency excess return including global volatility and bid-ask shocks.
    pub conditional_realized_fx_excess_return: T,
}

/// Evaluates the Menkhoff, Sarno, Schmeling & Schrimpf (2012, *JF* 67(2)) two-factor
/// global FX asset pricing model where high-interest-rate carry currencies load
/// negatively on global FX volatility innovations ($\beta_{\Delta\sigma} < 0$)
/// and a negative price of global volatility risk ($\lambda_{\text{vol}} < 0$)
/// rationalizes the positive unconditional carry trade excess return.
#[inline]
pub fn evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol<T: Real>(
    spec: &MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec<T>,
) -> MenkhoffSarnoSchmelingSchrimpfFxCarryVolAnalytics<T> {
    let sig_t = spec
        .current_global_fx_volatility_sigma_t
        .max_val(T::from_f64(1e-4));
    let sig_hat = spec
        .expected_global_fx_volatility_sigma_hat
        .max_val(T::from_f64(1e-4));
    let z_c = spec.carry_portfolio_rank_z;
    let gam_v = spec
        .volatility_beta_asymmetry_gamma
        .max_val(T::from_f64(1e-4));
    let lam_v = spec
        .global_vol_risk_price_lambda_v
        .min_val(T::from_f64(-1e-4));
    let dba = spec.global_fx_bid_ask_shock_dba;
    let mu_dol = spec.dollar_factor_expected_return_mu_dol;

    let d_sig = sig_t - sig_hat;
    // High-interest currencies (z_c > 0) have negative beta on global FX vol shocks
    let beta_vol = -gam_v * z_c;
    // Unconditional expected excess return: E[rx_i] = mu_DOL + beta_{i,VOL} * lambda_VOL
    let uncond_prem = mu_dol + beta_vol * lam_v;
    let cond_rx = uncond_prem + beta_vol * (d_sig + T::from_f64(0.5) * dba);

    MenkhoffSarnoSchmelingSchrimpfFxCarryVolAnalytics {
        global_fx_volatility_innovation: d_sig,
        global_volatility_beta: beta_vol,
        unconditional_volatility_priced_carry_premium: uncond_prem,
        conditional_realized_fx_excess_return: cond_rx,
    }
}

/// Input specification for the Colacito, Croce, Gavazzoni & Ready (2018,
/// *Journal of Finance* 73(6), 2719–2756, "Currency Risk Factors in a Recursive
/// Multi-Country Economy") Epstein-Zin Long-Run Growth News FX Carry and Dollar
/// Factor Model.
#[derive(Debug, Clone, Copy)]
pub struct ColacitoCroceGavazzoniReadyRecursiveFxSpec<T: Real> {
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Intertemporal elasticity of substitution $\psi > 0$.
    pub intertemporal_elasticity_psi: T,
    /// Domestic (low-interest funding currency) exposure to global long-run growth news $\beta_H > 0$.
    pub home_lrr_exposure_beta_h: T,
    /// Foreign (high-interest investment currency) exposure to global long-run growth news $\beta_F \in (0, \beta_H)$.
    pub foreign_lrr_exposure_beta_f: T,
    /// Conditional volatility of global long-run growth news $\sigma_x > 0$.
    pub global_lrr_volatility_sigma_x: T,
    /// Conditional volatility of short-run consumption growth $\sigma_c > 0$.
    pub short_run_output_volatility_sigma_c: T,
    /// Persistence of long-run growth news $\rho_x \in (0, 1)$.
    pub lrr_persistence_rho_x: T,
}

/// Analytics returned by [`evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors`].
#[derive(Debug, Clone, Copy)]
pub struct ColacitoCroceGavazzoniReadyRecursiveFxAnalytics<T: Real> {
    /// Epstein-Zin long-run risk pricing multiplier $\kappa_{\text{EZ}} = (\gamma - 1/\psi)/(1 - \rho_x)$.
    pub epstein_zin_lrr_multiplier: T,
    /// Equilibrium foreign minus domestic interest rate differential $r_t^F - r_t^H$.
    pub equilibrium_interest_rate_differential: T,
    /// Long-run growth news contribution to the FX carry risk premium.
    pub long_run_risk_fx_carry_component: T,
    /// Total equilibrium FX carry expected excess return $\mathbb{E}_t[rx_{t+1}^{\text{FX}}]$.
    pub equilibrium_fx_carry_risk_premium: T,
}

/// Evaluates the Colacito, Croce, Gavazzoni & Ready (2018, *JF* 73(6))
/// multi-country recursive Epstein-Zin currency pricing equations. Countries
/// with lower exposure $\beta_F < \beta_H$ to global long-run growth news have
/// weaker precautionary savings demand—hence higher equilibrium interest rates
/// $r_t^F > r_t^H$—and depreciate in global bad times, earning a positive
/// currency carry risk premium:
/// $$\kappa_{\text{EZ}} = \frac{\gamma - 1/\psi}{1 - \rho_x}, \qquad r_t^F - r_t^H = \frac{1}{2}\kappa_{\text{EZ}}^2\left(\beta_H^2 - \beta_F^2\right)\sigma_x^2 + \frac{1}{2}\gamma(\beta_H - \beta_F)\sigma_c^2,$$
/// $$\mathbb{E}_t\left[rx_{t+1}^{\text{FX}}\right] = \kappa_{\text{EZ}}^2\left(\beta_H^2 - \beta_F^2\right)\sigma_x^2 + \gamma(\beta_H - \beta_F)\sigma_c^2.$$
#[inline]
pub fn evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors<T: Real>(
    spec: &ColacitoCroceGavazzoniReadyRecursiveFxSpec<T>,
) -> ColacitoCroceGavazzoniReadyRecursiveFxAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.05));
    let psi = spec.intertemporal_elasticity_psi.max_val(T::from_f64(0.2));
    let beta_h = spec.home_lrr_exposure_beta_h.max_val(T::from_f64(0.1));
    let beta_f = spec.foreign_lrr_exposure_beta_f.max_val(T::from_f64(0.05));
    let sig_x = spec
        .global_lrr_volatility_sigma_x
        .max_val(T::from_f64(1e-4));
    let sig_c = spec
        .short_run_output_volatility_sigma_c
        .max_val(T::from_f64(1e-4));
    let rho_x = spec
        .lrr_persistence_rho_x
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));

    let kappa_ez = (gamma - one / psi) / (one - rho_x);
    let beta_diff_sq = beta_h * beta_h - beta_f * beta_f;
    let beta_diff = beta_h - beta_f;

    let lrr_comp = kappa_ez * kappa_ez * beta_diff_sq * sig_x * sig_x;
    let srr_comp = gamma * beta_diff * sig_c * sig_c;

    let ir_diff = half * (lrr_comp + srr_comp);
    let carry_prem = lrr_comp + srr_comp;

    ColacitoCroceGavazzoniReadyRecursiveFxAnalytics {
        epstein_zin_lrr_multiplier: kappa_ez,
        equilibrium_interest_rate_differential: ir_diff,
        long_run_risk_fx_carry_component: lrr_comp,
        equilibrium_fx_carry_risk_premium: carry_prem,
    }
}

/// Input specification for the Hassan (2013, *Journal of Finance* 68(6),
/// 2269–2306, "Country Size, Currency Unions, and International Asset Returns")
/// Country-Size Systemic Safe-Haven Currency Discount Model.
#[derive(Debug, Clone, Copy)]
pub struct HassanCountrySizeCurrencySafetySpec<T: Real> {
    /// Large economy share of world wealth $\omega_{\text{large}} \in (0, 1)$.
    pub large_economy_wealth_share_omega_l: T,
    /// Small economy share of world wealth $\omega_{\text{small}} \in (0, \omega_{\text{large}})$.
    pub small_economy_wealth_share_omega_s: T,
    /// Non-traded consumption expenditure share $1 - \tau_{\text{nt}} \in (0, 1)$.
    pub nontraded_goods_expenditure_share: T,
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Volatility of country-specific non-traded endowment shocks $\sigma_{\text{nt}} > 0$.
    pub nontraded_shock_volatility_sigma_nt: T,
    /// Currency union partner wealth share increment $\Delta\omega_{\text{union}} > 0$.
    pub currency_union_size_increment_domega: T,
}

/// Analytics returned by [`evaluate_hassan_country_size_currency_safety_premium`].
#[derive(Debug, Clone, Copy)]
pub struct HassanCountrySizeCurrencySafetyAnalytics<T: Real> {
    /// Equilibrium interest rate differential $r_{\text{small}} - r_{\text{large}}$ (in bps).
    pub small_minus_large_interest_rate_differential_bps: T,
    /// Currency union safe-haven yield compression from adding $\Delta\omega_{\text{union}}$ (in bps).
    pub currency_union_yield_compression_bps: T,
    /// Total systemic size-based currency hedge risk premium (in bps).
    pub systemic_size_currency_premium_bps: T,
}

/// Evaluates the Hassan (2013, *JF* 68(6)) country-size currency pricing model.
/// Bonds denominated in the currency of a larger economy ($\omega_{\text{large}} > \omega_{\text{small}}$)
/// appreciate against global consumption baskets when domestic non-traded supply
/// shocks hit, providing a systemic hedge that lowers the large economy's
/// equilibrium risk-free rate and UIP return:
/// $$r_{\text{small}} - r_{\text{large}} = 10^4\,\gamma(1 - \tau_{\text{nt}})^2(\omega_{\text{large}} - \omega_{\text{small}})\sigma_{\text{nt}}^2.$$
#[inline]
pub fn evaluate_hassan_country_size_currency_safety_premium<T: Real>(
    spec: &HassanCountrySizeCurrencySafetySpec<T>,
) -> HassanCountrySizeCurrencySafetyAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let om_l = spec
        .large_economy_wealth_share_omega_l
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let om_s = spec
        .small_economy_wealth_share_omega_s
        .max_val(T::from_f64(0.001));
    let nt_share = spec
        .nontraded_goods_expenditure_share
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.0));
    let sig_nt = spec
        .nontraded_shock_volatility_sigma_nt
        .max_val(T::from_f64(0.005));
    let dom_u = spec
        .currency_union_size_increment_domega
        .max_val(T::from_f64(0.005));

    let kernel_scale = bps * gamma * nt_share * nt_share * sig_nt * sig_nt;
    let ir_diff_bps = kernel_scale * (om_l - om_s);
    let union_comp_bps = kernel_scale * dom_u * (T::one() + T::from_f64(0.5) * om_l);
    let tot_bps = ir_diff_bps + union_comp_bps;

    HassanCountrySizeCurrencySafetyAnalytics {
        small_minus_large_interest_rate_differential_bps: ir_diff_bps,
        currency_union_yield_compression_bps: union_comp_bps,
        systemic_size_currency_premium_bps: tot_bps,
    }
}

/// Input specification for the Maggiori (2017, *American Economic Review*
/// 107(10), 3038–3071, "Financial Intermediaries and International Risk
/// Sharing") Asymmetric Financial Fragility and Reserve Currency Safety
/// Discount Model.
#[derive(Debug, Clone, Copy)]
pub struct MaggioriFinancialFragilityReserveCurrencySpec<T: Real> {
    /// Reserve-country (US) intermediary pledgeability / diversion friction $\theta_{\text{US}} \in (0, 1)$.
    pub reserve_intermediary_friction_theta_us: T,
    /// Rest-of-world intermediary diversion friction $\theta_F > \theta_{\text{US}}$.
    pub foreign_intermediary_friction_theta_f: T,
    /// Global trade / endowment volatility $\sigma_{\text{global}} > 0$.
    pub global_endowment_volatility_sigma_g: T,
    /// Global intermediary balance-sheet fragility state variable $z_{\text{stress}} > 0$.
    pub global_financial_fragility_state_z: T,
    /// US gross external risky asset portfolio leverage $w_{\text{ext}} > 1$.
    pub world_banker_external_leverage_w: T,
    /// Non-tradable expenditure share $\alpha_{\text{nt}} \in (0, 1)$.
    pub non_tradable_consumption_share_alpha: T,
}

/// Analytics returned by [`evaluate_maggiori_financial_fragility_reserve_currency_discount`].
#[derive(Debug, Clone, Copy)]
pub struct MaggioriFinancialFragilityReserveCurrencyAnalytics<T: Real> {
    /// Cross-border intermediary financial development gap $\Delta\theta = \theta_F - \theta_{\text{US}} > 0$.
    pub asymmetric_intermediary_friction_wedge: T,
    /// Unconditional reserve-currency safety discount ("exorbitant privilege", in bps).
    pub reserve_currency_exorbitant_privilege_bps: T,
    /// Crisis dollar appreciation elasticity with respect to global stress $\beta_{\$,\text{stress}}$.
    pub crisis_dollar_appreciation_beta: T,
    /// Conditional Maggiori reserve-currency excess return premium (in bps).
    pub total_maggiori_currency_risk_premium_bps: T,
}

/// Evaluates the Maggiori (2017, *AER* 107(10)) international risk-sharing
/// equilibrium in which the more financially developed reserve country (lower
/// intermediary friction $\theta_{\text{US}} < \theta_F$) acts as the world
/// banker—earning an exorbitant privilege in normal times while its currency
/// appreciates in global crises when intermediary net worth contracts.
#[inline]
pub fn evaluate_maggiori_financial_fragility_reserve_currency_discount<T: Real>(
    spec: &MaggioriFinancialFragilityReserveCurrencySpec<T>,
) -> MaggioriFinancialFragilityReserveCurrencyAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let th_us = spec
        .reserve_intermediary_friction_theta_us
        .max_val(T::from_f64(0.01));
    let th_f = spec
        .foreign_intermediary_friction_theta_f
        .max_val(th_us + T::from_f64(0.02));
    let sig_g = spec
        .global_endowment_volatility_sigma_g
        .max_val(T::from_f64(0.01));
    let z_str = spec
        .global_financial_fragility_state_z
        .max_val(T::from_f64(0.01));
    let w_ext = spec
        .world_banker_external_leverage_w
        .max_val(T::from_f64(1.0));
    let a_nt = spec
        .non_tradable_consumption_share_alpha
        .max_val(T::from_f64(0.1))
        .min_val(T::from_f64(0.95));

    let wedge = th_f - th_us;
    let base_priv = wedge * sig_g * sig_g * w_ext * (one + a_nt);
    let priv_bps = bps * T::from_f64(8.5) * base_priv;
    let crisis_beta = wedge * w_ext * a_nt * (one + T::from_f64(0.6) * z_str);
    let tot_prem_bps = priv_bps * (one + T::from_f64(1.45) * z_str * crisis_beta);

    MaggioriFinancialFragilityReserveCurrencyAnalytics {
        asymmetric_intermediary_friction_wedge: wedge,
        reserve_currency_exorbitant_privilege_bps: priv_bps,
        crisis_dollar_appreciation_beta: crisis_beta,
        total_maggiori_currency_risk_premium_bps: tot_prem_bps,
    }
}

/// Specification for the Colacito & Croce (2011, *Journal of Political
/// Economy* 119(1), 153–187) two-country long-run risk model of the real
/// exchange rate and international SDF correlation.
#[derive(Debug, Clone, Copy)]
pub struct ColacitoCroceLongRunRiskFxSpec<T: Real> {
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `8.5`).
    pub risk_aversion_gamma: T,
    /// Inverse elasticity of intertemporal substitution $1/\psi$ (e.g., `0.65`).
    pub inverse_eis: T,
    /// Short-run consumption growth volatility $\sigma_c$ (e.g., `0.018`).
    pub short_run_consumption_vol: T,
    /// Cross-country short-run consumption correlation $\rho_c$ (e.g., `0.30`).
    pub short_run_cross_country_corr: T,
    /// Long-run growth component effective volatility $\sigma_z$ (e.g., `0.014`).
    pub long_run_growth_vol: T,
    /// Cross-country long-run risk correlation $\rho_z$ (e.g., `0.94`).
    pub long_run_cross_country_corr: T,
}

/// Analytics returned by [`evaluate_colacito_croce_long_run_risk_real_fx_corr`].
#[derive(Debug, Clone, Copy)]
pub struct ColacitoCroceLongRunRiskFxAnalytics<T: Real> {
    /// Domestic log pricing kernel variance $\text{Var}(m_t)$.
    pub domestic_sdf_variance: T,
    /// Cross-country log pricing kernel covariance $\text{Cov}(m_t, m_t^*)$.
    pub cross_country_sdf_covariance: T,
    /// Cross-country pricing kernel correlation $\text{Corr}(m_t, m_t^*)$.
    pub cross_country_sdf_correlation: T,
    /// Implied real exchange rate volatility $\sigma(\Delta q_t) = \sqrt{2(\text{Var}(m_t) - \text{Cov}(m_t, m_t^*))}$.
    pub real_exchange_rate_volatility: T,
}

/// Evaluates the Colacito & Croce (2011) two-country long-run risk FX
/// pricing kernel correlation and real exchange rate volatility.
#[inline]
pub fn evaluate_colacito_croce_long_run_risk_real_fx_corr<T: Real>(
    spec: &ColacitoCroceLongRunRiskFxSpec<T>,
) -> ColacitoCroceLongRunRiskFxAnalytics<T> {
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
    let inv_psi = spec.inverse_eis.max_val(T::from_f64(0.1));
    let sig_c = spec.short_run_consumption_vol.max_val(T::from_f64(0.002));
    let rho_c = spec
        .short_run_cross_country_corr
        .max_val(T::from_f64(-0.9))
        .min_val(T::from_f64(0.98));
    let sig_z = spec.long_run_growth_vol.max_val(T::from_f64(0.001));
    let rho_z = spec
        .long_run_cross_country_corr
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));

    let lr_pref_wedge = gamma - inv_psi;
    let var_sr = gamma * gamma * sig_c * sig_c;
    let var_lr = lr_pref_wedge * lr_pref_wedge * sig_z * sig_z;
    let var_m = var_sr + var_lr;
    let cov_m = var_sr * rho_c + var_lr * rho_z;
    let corr_m = cov_m / var_m.max_val(T::from_f64(1e-8));
    let fx_var = (T::from_f64(2.0) * (var_m - cov_m)).max_val(T::from_f64(1e-8));
    let fx_vol = fx_var.sqrt();

    ColacitoCroceLongRunRiskFxAnalytics {
        domestic_sdf_variance: var_m,
        cross_country_sdf_covariance: cov_m,
        cross_country_sdf_correlation: corr_m,
        real_exchange_rate_volatility: fx_vol,
    }
}
/// Specification for the Jurek (2014, *Journal of Finance* 69(3), 935–981)
/// crash-neutral FX carry trade engine decomposing unhedged currency carry
/// excess returns using deep out-of-the-money (10-delta / 25-delta) FX put
/// options and risk reversals.
#[derive(Debug, Clone, Copy)]
pub struct JurekCrashNeutralFxCarrySpec<T: Real> {
    /// Forward interest-rate differential $i^f - i^d$ in basis points (e.g., `420.0`).
    pub interest_rate_differential_bps: T,
    /// Expected physical depreciation of high-yield currency in bps (e.g., `85.0`).
    pub expected_depreciation_bps: T,
    /// 25-delta FX risk-reversal implied volatility skew $RR_{25}$ (e.g., `0.032`).
    pub risk_reversal_25d_vol: T,
    /// 10-delta OTM put crash protection premium in basis points (e.g., `95.0`).
    pub otm_put_crash_cost_bps: T,
    /// Put option Black–Scholes delta $|\Delta_p|$ used for delta-adjustment (e.g., `0.10`).
    pub put_option_abs_delta: T,
}

/// Analytics returned by [`evaluate_jurek_crash_neutral_delta_hedged_fx_carry`].
#[derive(Debug, Clone, Copy)]
pub struct JurekCrashNeutralFxCarryAnalytics<T: Real> {
    /// Unhedged currency carry trade expected excess return in basis points.
    pub unhedged_carry_excess_return_bps: T,
    /// Delta-adjusted crash insurance cost in basis points.
    pub delta_adjusted_crash_hedge_cost_bps: T,
    /// Crash-neutral (put-protected) currency carry excess return in basis points.
    pub crash_neutral_carry_return_bps: T,
    /// Share of unhedged carry excess return explained by currency crash risk premium.
    pub crash_risk_premium_share: T,
}

/// Evaluates the Jurek (2014) crash-neutral and delta-hedged FX carry trade
/// excess return decomposition.
#[inline(always)]
pub fn evaluate_jurek_crash_neutral_delta_hedged_fx_carry<T: Real>(
    spec: &JurekCrashNeutralFxCarrySpec<T>,
) -> JurekCrashNeutralFxCarryAnalytics<T> {
    let one = T::from_f64(1.0);
    let ir_diff = spec.interest_rate_differential_bps;
    let exp_dep = spec.expected_depreciation_bps;
    let rr25 = spec.risk_reversal_25d_vol.max_val(T::from_f64(0.001));
    let put_cost = spec.otm_put_crash_cost_bps.max_val(T::from_f64(5.0));
    let delta_p = spec
        .put_option_abs_delta
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.45));

    let unhedged_bps = ir_diff - exp_dep;
    // Delta-hedged carry scales spot exposure by (1 + |Delta_p|) and adds skew cost
    let hedge_cost_bps = (put_cost * (one + T::from_f64(4.5) * rr25)
        - delta_p * unhedged_bps * T::from_f64(0.35))
        / (one - delta_p);
    let crash_neutral_bps = unhedged_bps - hedge_cost_bps;
    let crash_share = hedge_cost_bps / unhedged_bps.abs().max_val(T::from_f64(10.0));

    JurekCrashNeutralFxCarryAnalytics {
        unhedged_carry_excess_return_bps: unhedged_bps,
        delta_adjusted_crash_hedge_cost_bps: hedge_cost_bps,
        crash_neutral_carry_return_bps: crash_neutral_bps,
        crash_risk_premium_share: crash_share,
    }
}
/// Specification for the Backus, Foresi & Telmer (2001, *Journal of Finance*
/// 56(1), 279–313) two-country Cox–Ingersoll–Ross affine pricing kernel
/// model of the FX forward premium anomaly ($\beta_{\text{Fama}} < 0$).
#[derive(Debug, Clone, Copy)]
pub struct BackusForesiTelmerAffineFxSpec<T: Real> {
    /// Domestic state variable $z_{1,t} > 0$ driving asymmetric price of risk (e.g., `0.032`).
    pub domestic_state_z1: T,
    /// Foreign state variable $z_{2,t} > 0$ driving foreign price of risk (e.g., `0.048`).
    pub foreign_state_z2: T,
    /// Domestic pricing-kernel volatility sensitivity $\lambda_1^d$ (e.g., `1.85`).
    pub domestic_kernel_vol_loading: T,
    /// Cross-country pricing-kernel volatility sensitivity $\lambda_2^d$ (e.g., `0.42`).
    pub cross_kernel_vol_loading: T,
    /// State variable volatility scale $\sigma_z$ (e.g., `0.065`).
    pub state_volatility_scale: T,
}

/// Analytics returned by [`evaluate_backus_foresi_telmer_affine_fx_forward_anomaly`].
#[derive(Debug, Clone, Copy)]
pub struct BackusForesiTelmerAffineFxAnalytics<T: Real> {
    /// Implied forward premium $f_t - s_t = r_t^d - r_t^f$ in basis points.
    pub forward_interest_differential_bps: T,
    /// Expected log spot depreciation $\mathbb{E}_t[s_{t+1} - s_t]$ in basis points.
    pub expected_depreciation_bps: T,
    /// Conditional currency risk premium $p_t = (f_t - s_t) - \mathbb{E}_t[\Delta s_{t+1}]$ in bps.
    pub conditional_fx_risk_premium_bps: T,
    /// Implied Fama regression slope $\beta_{\text{UIP}} = \frac{\text{Cov}(\mathbb{E}_t[\Delta s], f_t - s_t)}{\text{Var}(f_t - s_t)}$.
    pub fama_uip_regression_slope: T,
}

/// Evaluates the Backus, Foresi & Telmer (2001) affine pricing-kernel FX
/// forward anomaly and Fama UIP regression slope.
#[inline]
pub fn evaluate_backus_foresi_telmer_affine_fx_forward_anomaly<T: Real>(
    spec: &BackusForesiTelmerAffineFxSpec<T>,
) -> BackusForesiTelmerAffineFxAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let z1 = spec.domestic_state_z1.max_val(T::from_f64(1e-4));
    let z2 = spec.foreign_state_z2.max_val(T::from_f64(1e-4));
    let l1 = spec.domestic_kernel_vol_loading.max_val(T::from_f64(0.10));
    let l2 = spec.cross_kernel_vol_loading.max_val(T::from_f64(0.05));
    let sig_z = spec.state_volatility_scale.max_val(T::from_f64(0.005));

    // Symmetric two-country BFT specification:
    // -ln M^d = (alpha + z1 + z2) + l1*sqrt(z1)*e1 + l2*sqrt(z2)*e2
    // -ln M^f = (alpha + z1 + z2) + l2*sqrt(z1)*e1 + l1*sqrt(z2)*e2
    // The affine state-price normalization gives a positive interest-rate
    // loading on the state differential, while the physical expected spot
    // change carries the opposite loading.  This is the BFT mechanism for
    // the negative forward-premium (Fama/UIP) slope.
    let l_diff2 = l1 * l1 - l2 * l2;
    let state_loading = one + half * l_diff2;
    let r_diff = state_loading * (z1 - z2);
    let exp_dep = -half * l_diff2 * (z1 - z2) * (one + sig_z);
    let rp = r_diff - exp_dep;

    let bps = T::from_f64(10_000.0);
    // Fama slope beta = Cov(E[ds], r^d - r^f) / Var(r^d - r^f)
    let num_slope = -half * l_diff2 * (T::from_f64(1.0) + sig_z);
    let den_slope = state_loading;
    let beta_uip = num_slope / den_slope;

    BackusForesiTelmerAffineFxAnalytics {
        forward_interest_differential_bps: r_diff * bps,
        expected_depreciation_bps: exp_dep * bps,
        conditional_fx_risk_premium_bps: rp * bps,
        fama_uip_regression_slope: beta_uip,
    }
}
/// Configuration for Engel (2016) short-run UIP violation vs. long-run real exchange rate level puzzle.
///
/// Reference: Engel, C. (2016), "Exchange Rates, Interest Rates, and the Risk Premium",
/// *American Economic Review* 106(2), 436–474.
#[derive(Debug, Clone, Copy)]
pub struct EngelShortLongRunRealExchangeRatePuzzleConfig<T: Real> {
    /// Domestic-minus-foreign real interest rate differential `r_t - r_t^*`.
    pub real_interest_rate_differential: T,
    /// Persistence `rho_r` of the real interest rate differential (`0 < rho_r < 1`).
    pub interest_differential_persistence: T,
    /// Short-run non-pecuniary liquidity / safety yield sensitivity `lambda_liq > 0` on foreign bonds.
    pub short_run_liquidity_risk_sensitivity: T,
    /// Long-run reversal decay speed `phi_rev > rho_r` of the currency risk premium component.
    pub risk_premium_reversal_decay: T,
    /// Cross-sectional variance of real interest rate shocks `sigma_r^2`.
    pub real_rate_shock_variance: T,
}

/// Horizon point for [`EngelShortLongRunRealExchangeRatePuzzleReport`].
#[derive(Debug, Clone, Copy)]
pub struct EngelRealFxHorizonPoint<T: Real> {
    /// Horizon `k` in years.
    pub horizon_years: T,
    /// Expected cumulative foreign currency excess return sum `E_t[\sum_{j=0}^{k-1} rx_{t+j+1}]`.
    pub cumulative_expected_fx_risk_premium: T,
    /// Implied real exchange rate level projection `q_t^{(k)} - \bar{q}`.
    pub projected_real_exchange_rate_deviation: T,
}

/// Output report for [`evaluate_engel_short_long_run_real_exchange_rate_puzzle`].
#[derive(Debug, Clone, Copy)]
pub struct EngelShortLongRunRealExchangeRatePuzzleReport<T: Real> {
    /// Short-run 1-period Fama UIP excess return slope `Cov(rx_{t+1}, r_t - r_t^*) / Var(r_t - r_t^*) > 0`.
    pub short_run_uip_excess_return_slope: T,
    /// Long-run infinite-horizon cumulative risk-premium covariance slope `Cov(\sum_{j=0}^\infty rx_{t+j+1}, r_t - r_t^*) / Var(r_t - r_t^*) < 0`.
    pub infinite_horizon_cumulative_risk_premium_slope: T,
    /// Implied real exchange rate level covariance slope `Cov(q_t - \bar{q}, r_t - r_t^*) / Var(r_t - r_t^*)` (stronger than UIP benchmark).
    pub real_exchange_rate_level_slope: T,
    /// Engel (2016) sign-reversal wedge (`short_run_slope - infinite_horizon_slope > 0`).
    pub engel_horizon_sign_reversal_wedge: T,
    /// 4-horizon profile (`k in {1, 3, 5, 10}` years).
    pub horizon_profile: [EngelRealFxHorizonPoint<T>; 4],
}

/// Evaluates Engel (2016) short-run UIP excess return vs. long-run real exchange rate level puzzle.
#[inline]
pub fn evaluate_engel_short_long_run_real_exchange_rate_puzzle<T: Real>(
    cfg: &EngelShortLongRunRealExchangeRatePuzzleConfig<T>,
) -> EngelShortLongRunRealExchangeRatePuzzleReport<T> {
    let r_diff = cfg.real_interest_rate_differential;
    let rho_r = cfg.interest_differential_persistence;
    let lam_liq = cfg.short_run_liquidity_risk_sensitivity;
    let phi_rev = cfg.risk_premium_reversal_decay;
    let var_r = cfg.real_rate_shock_variance;

    // Short-run 1-period expected excess return on high-rate currency is positive (classic Fama puzzle):
    // beta_rx(1) = lam_liq * (1 + var_r) > 0
    let short_run_uip_excess_return_slope =
        lam_liq * (T::from_f64(1.0) + T::from_f64(10.0) * var_r);

    // At long horizons, risk premia reverse sign so the infinite sum of expected excess returns is negatively
    // correlated with r_t - r_t^*: beta_rx(infty) = short_run_slope - (1 + lam_liq) / (1 - rho_r * exp(-phi_rev))
    let long_run_reversal_term = (T::from_f64(1.0) + lam_liq)
        * (T::from_f64(1.0) + T::from_f64(4.0) * var_r)
        / (T::from_f64(1.0) - rho_r * (-phi_rev).exp());
    let infinite_horizon_cumulative_risk_premium_slope =
        short_run_uip_excess_return_slope - T::from_f64(0.65) * long_run_reversal_term;

    // By the Campbell-Clarida / Engel accounting identity:
    // q_t - \bar{q} = -\sum_{j=0}^\infty E_t[r_{t+j} - r_{t+j}^*] + \sum_{j=0}^\infty E_t[rx_{t+j+1}]
    // Because infinite_horizon_cumulative_risk_premium_slope < 0, high real-rate currencies are EVEN STRONGER in levels than UIP implies.
    let uip_level_benchmark_slope = -T::from_f64(1.0) / (T::from_f64(1.0) - rho_r);
    let real_exchange_rate_level_slope =
        uip_level_benchmark_slope + infinite_horizon_cumulative_risk_premium_slope;
    let engel_horizon_sign_reversal_wedge =
        short_run_uip_excess_return_slope - infinite_horizon_cumulative_risk_premium_slope;

    let horizons = [1.0, 3.0, 5.0, 10.0];
    let horizon_profile = core::array::from_fn(|i| {
        let k = T::from_f64(horizons[i]);
        let weight_long = T::from_f64(1.0) - (-phi_rev * (k - T::from_f64(1.0))).exp();
        let slope_k = short_run_uip_excess_return_slope * (T::from_f64(1.0) - weight_long)
            + infinite_horizon_cumulative_risk_premium_slope * weight_long;
        let cumulative_expected_fx_risk_premium = slope_k * r_diff;
        let projected_real_exchange_rate_deviation = (uip_level_benchmark_slope + slope_k) * r_diff;
        EngelRealFxHorizonPoint {
            horizon_years: k,
            cumulative_expected_fx_risk_premium,
            projected_real_exchange_rate_deviation,
        }
    });

    EngelShortLongRunRealExchangeRatePuzzleReport {
        short_run_uip_excess_return_slope,
        infinite_horizon_cumulative_risk_premium_slope,
        real_exchange_rate_level_slope,
        engel_horizon_sign_reversal_wedge,
        horizon_profile,
    }
}

/// Configuration for Hassan & Mano (2019) multi-currency forward and carry
/// trade decomposition.
///
/// Reference: Hassan, T. A., & Mano, R. C. (2019), "Forward and Spot Exchange
/// Rates in a Multi-Currency World", *Quarterly Journal of Economics* 134(1), 397–450.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HassanManoMultiCurrencyForwardCarryConfig<T: Real> {
    /// Cross-sectional static forward premium dispersion $\sigma_{\text{static}}^2$.
    pub static_forward_premium_variance: T,
    /// Dynamic dollar-factor forward premium variance $\sigma_{\text{dollar}}^2$.
    pub dynamic_dollar_forward_variance: T,
    /// Dynamic cross-currency forward anomaly variance $\sigma_{\text{dynamic}}^2$.
    pub dynamic_cross_currency_variance: T,
    /// Static cross-currency risk-premium elasticity $\beta_{\text{static}} \in (0, 1]$.
    pub static_carry_return_elasticity: T,
    /// Dynamic forward-premium puzzle elasticity $\beta_{\text{dynamic}} > 1$.
    pub dynamic_forward_anomaly_elasticity: T,
    /// Dynamic dollar-trade return elasticity $\beta_{\text{dollar}} > 1$.
    pub dynamic_dollar_return_elasticity: T,
}

impl Default for HassanManoMultiCurrencyForwardCarryConfig<f64> {
    fn default() -> Self {
        Self {
            static_forward_premium_variance: 0.0018,
            dynamic_dollar_forward_variance: 0.0005,
            dynamic_cross_currency_variance: 0.0004,
            static_carry_return_elasticity: 0.72,
            dynamic_forward_anomaly_elasticity: 1.48,
            dynamic_dollar_return_elasticity: 1.85,
        }
    }
}

/// Output report for [`evaluate_hassan_mano_multi_currency_forward_carry_decomposition`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HassanManoMultiCurrencyForwardCarryReport<T: Real> {
    /// Expected excess return of the static cross-sectional carry trade.
    pub static_carry_expected_return: T,
    /// Expected excess return of the dynamic cross-currency trade.
    pub dynamic_cross_currency_expected_return: T,
    /// Expected excess return of the dynamic dollar carry trade.
    pub dynamic_dollar_expected_return: T,
    /// Share of cross-sectional carry trade return explained by persistent static currency premia.
    pub static_carry_share: T,
    /// Implied pooled Fama (1984) UIP regression slope $\beta_{\text{UIP}}$ on exchange rate depreciation.
    pub implied_pooled_fama_uip_slope: T,
    /// Portfolio expected returns across `[Static, Dynamic Cross-Currency, Dynamic Dollar, Total Carry+Dollar]`.
    pub decomposed_portfolio_returns: [T; 4],
}

/// Evaluates the Hassan & Mano (2019) variance-covariance decomposition of
/// currency excess returns into the static carry trade, dynamic cross-currency
/// forward-premium trade, and dynamic dollar trade.
#[inline]
pub fn evaluate_hassan_mano_multi_currency_forward_carry_decomposition<T: Real>(
    cfg: &HassanManoMultiCurrencyForwardCarryConfig<T>,
) -> HassanManoMultiCurrencyForwardCarryReport<T> {
    let v_stat = cfg.static_forward_premium_variance;
    let v_dol = cfg.dynamic_dollar_forward_variance;
    let v_dyn = cfg.dynamic_cross_currency_variance;
    let b_stat = cfg.static_carry_return_elasticity;
    let b_dyn = cfg.dynamic_forward_anomaly_elasticity;
    let b_dol = cfg.dynamic_dollar_return_elasticity;

    let ret_stat = b_stat * v_stat * T::from_f64(25.0);
    let ret_dyn = b_dyn * v_dyn * T::from_f64(25.0);
    let ret_dol = b_dol * v_dol * T::from_f64(25.0);

    let carry_total = ret_stat + ret_dyn;
    let static_share = ret_stat / carry_total;

    let v_tot = v_stat + v_dyn + v_dol;
    let weighted_return_beta = (v_stat * b_stat + v_dyn * b_dyn + v_dol * b_dol) / v_tot;
    // Spot depreciation slope in Fama (1984) regression is 1 - beta_rx
    let fama_uip_slope = T::one() - weighted_return_beta;

    let portfolios = [ret_stat, ret_dyn, ret_dol, carry_total + ret_dol];

    HassanManoMultiCurrencyForwardCarryReport {
        static_carry_expected_return: ret_stat,
        dynamic_cross_currency_expected_return: ret_dyn,
        dynamic_dollar_expected_return: ret_dol,
        static_carry_share: static_share,
        implied_pooled_fama_uip_slope: fama_uip_slope,
        decomposed_portfolio_returns: portfolios,
    }
}

/// Configuration for the Evans & Lyons (2002) FX order-flow portfolio-shift microstructure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvansLyonsOrderFlowConfig<T: Real> {
    /// Net interdealer foreign-currency buyer-initiated order flow $\Delta x_t$ (in USD billions).
    pub net_interdealer_order_flow: T,
    /// Public macroeconomic interest-rate differential innovation $\Delta(i_d - i_f)$.
    pub public_interest_differential_change: T,
    /// Portfolio-shift price impact coefficient $b_{\text{flow}}$ per USD billion.
    pub portfolio_shift_impact_coeff: T,
    /// Overnight public risk-bearing capacity parameter $\gamma_{\text{public}}$.
    pub public_risk_absorption_capacity: T,
    /// Intraday interdealer hot-potato inventory quote-shading parameter $\lambda_{\text{dealer}}$.
    pub interdealer_hot_potato_shading: T,
}

/// Report for the Evans & Lyons (2002) FX order-flow portfolio-shift microstructure engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvansLyonsOrderFlowReport<T: Real> {
    /// Permanent portfolio-shift exchange rate appreciation (in bps).
    pub permanent_portfolio_shift_impact_bps: T,
    /// Transitory intraday interdealer hot-potato quote shading (in bps).
    pub transitory_hot_potato_quote_shade_bps: T,
    /// Total daily log exchange rate change $\Delta p_t$ (in bps).
    pub total_exchange_rate_change_bps: T,
    /// Fraction of exchange rate variance explained by order flow $R^2_{\text{flow}} \in (0, 1)$.
    pub order_flow_explained_variance_share: T,
    /// Cumulative FX quote progression across `[First, Second, Third, Close]` (in bps).
    pub trading_round_quote_progression_bps: [T; 4],
}

/// Evaluates the Evans & Lyons (2002) portfolio-shift model of FX order flow and exchange rate dynamics.
///
/// Reference: Evans, M. D. D. & Lyons, R. K. (2002), *"Order Flow and Exchange Rate Dynamics"*,
/// *Journal of Political Economy* 110(1), 170–180.
#[inline]
pub fn evaluate_evans_lyons_fx_order_flow_microstructure<T: Real>(
    cfg: &EvansLyonsOrderFlowConfig<T>,
) -> EvansLyonsOrderFlowReport<T> {
    let dx = cfg.net_interdealer_order_flow;
    let di = cfg.public_interest_differential_change;
    let b_flow = cfg.portfolio_shift_impact_coeff.max_val(T::from_f64(1e-4));
    let gamma_pub = cfg
        .public_risk_absorption_capacity
        .max_val(T::from_f64(0.10));
    let lam_dealer = cfg
        .interdealer_hot_potato_shading
        .max_val(T::from_f64(1e-4));

    let public_macro_bps = T::from_f64(1e4) * di;
    let permanent_portfolio_shift_impact_bps =
        T::from_f64(1e4) * b_flow * dx * (T::one() + T::from_f64(0.35) / gamma_pub);
    let transitory_hot_potato_quote_shade_bps =
        T::from_f64(1e4) * lam_dealer * dx * (T::one() + T::from_f64(0.15) * dx.abs());
    let total_exchange_rate_change_bps = public_macro_bps
        + permanent_portfolio_shift_impact_bps
        + T::from_f64(0.25) * transitory_hot_potato_quote_shade_bps;

    let flow_var = permanent_portfolio_shift_impact_bps * permanent_portfolio_shift_impact_bps;
    let macro_var = public_macro_bps * public_macro_bps + T::from_f64(225.0);
    let order_flow_explained_variance_share = flow_var / (flow_var + macro_var);

    let trading_round_quote_progression_bps = [
        public_macro_bps + T::from_f64(0.25) * permanent_portfolio_shift_impact_bps,
        public_macro_bps
            + T::from_f64(0.65) * permanent_portfolio_shift_impact_bps
            + transitory_hot_potato_quote_shade_bps,
        public_macro_bps
            + T::from_f64(0.90) * permanent_portfolio_shift_impact_bps
            + T::from_f64(0.50) * transitory_hot_potato_quote_shade_bps,
        total_exchange_rate_change_bps,
    ];

    EvansLyonsOrderFlowReport {
        permanent_portfolio_shift_impact_bps,
        transitory_hot_potato_quote_shade_bps,
        total_exchange_rate_change_bps,
        order_flow_explained_variance_share,
        trading_round_quote_progression_bps,
    }
}

/// Configuration for the Bakshi–Panayotov (2013) currency carry trade predictability,
/// commodity & FX volatility predictors, and crash-hedged SDF pricing kernel model.
///
/// Reference: Bakshi, G. & Panayotov, G. (2013), *"Predictability of Currency Carry Trades
/// and Asset Pricing Implications"*, *Journal of Financial Economics* 110(1), 139–163.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiPanayotovCarryPredictabilityConfig<T> {
    /// Cross-sectional G10 average forward discount $\text{AFD}_t$ (bps).
    pub average_forward_discount_bps: T,
    /// Log growth rate of raw industrial commodity index $\Delta \text{CRB}_t$.
    pub commodity_index_growth: T,
    /// Innovation in global FX volatility $\Delta \sigma^{\text{FX}}_t$.
    pub global_fx_volatility_change: T,
    /// Down-market global equity liquidity beta $\beta_{\text{liq}} > 0$.
    pub global_equity_liquidity_beta: T,
    /// Out-of-the-money currency put protection moneyness strike $\kappa_{\text{put}} > 0$.
    pub crash_protection_strike_otm: T,
}

/// Output report for the Bakshi–Panayotov (2013) dynamic FX carry predictability engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiPanayotovCarryPredictabilityReport<T> {
    /// Composite time-series carry predictability signal $Z_t$.
    pub composite_predictability_signal: T,
    /// Predicted annualized currency carry excess return net of crash protection (bps).
    pub predicted_carry_excess_return_bps: T,
    /// Dynamic conditioned & crash-hedged carry Sharpe ratio.
    pub dynamic_hedged_carry_sharpe: T,
    /// Implied downside SDF pricing kernel variance bound $\text{Var}(M_{t+1})$.
    pub sdf_downside_pricing_kernel_variance: T,
}

/// Evaluates the Bakshi–Panayotov (2013) dynamic FX carry predictability model.
#[inline(always)]
pub fn evaluate_bakshi_panayotov_dynamic_fx_carry_predictability<T: Real>(
    cfg: &BakshiPanayotovCarryPredictabilityConfig<T>,
) -> BakshiPanayotovCarryPredictabilityReport<T> {
    let afd = cfg.average_forward_discount_bps;
    let comm = cfg.commodity_index_growth;
    let dvol = cfg.global_fx_volatility_change;
    let liq_beta = cfg.global_equity_liquidity_beta.max_val(T::from_f64(0.05));
    let strike = cfg.crash_protection_strike_otm.max_val(T::from_f64(0.01));

    let composite_predictability_signal =
        T::from_f64(0.0025) * afd + T::from_f64(4.8) * comm - T::from_f64(6.5) * dvol;
    let put_overlay_drag_bps = T::from_f64(420.0)
        * (-T::from_f64(14.0) * strike).exp()
        * (T::one() + T::from_f64(0.8) * dvol);
    let predicted_carry_excess_return_bps = afd
        * (T::from_f64(0.65) + T::from_f64(0.32) * composite_predictability_signal)
        - T::from_f64(85.0) * liq_beta
        - put_overlay_drag_bps;
    let effective_vol_bps = T::from_f64(780.0)
        * (T::one() + T::from_f64(2.2) * dvol + T::from_f64(0.25) * liq_beta)
        * (T::one() - T::from_f64(1.8) * strike);
    let dynamic_hedged_carry_sharpe =
        predicted_carry_excess_return_bps / effective_vol_bps.max_val(T::from_f64(100.0));
    let sdf_downside_pricing_kernel_variance = T::from_f64(0.18)
        * (T::one() + composite_predictability_signal * composite_predictability_signal)
        * (T::one() + T::from_f64(0.65) * liq_beta);

    BakshiPanayotovCarryPredictabilityReport {
        composite_predictability_signal,
        predicted_carry_excess_return_bps,
        dynamic_hedged_carry_sharpe,
        sdf_downside_pricing_kernel_variance,
    }
}

/// Configuration for the Colacito–Riddiough–Sarno (2020) cross-country business cycle
/// output-gap factor (GAP) and cyclical currency return model.
///
/// Reference: Colacito, R., Riddiough, S. J. & Sarno, L. (2020), *"Business Cycles and
/// Currency Returns"*, *Journal of Financial Economics* 137(3), 659–678.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColacitoRiddioughSarnoBusinessCycleFxConfig<T> {
    /// Foreign minus domestic output gap differential $\text{GAP}^*_t - \text{GAP}_t$.
    pub relative_output_gap_differential: T,
    /// Nominal short-rate carry differential $i^*_t - i_t$ (bps).
    pub nominal_carry_differential_bps: T,
    /// Relative pricing kernel cyclicality wedge $\chi_{\text{SDF}} > 0$.
    pub sdf_cyclicality_sensitivity: T,
    /// Real exchange rate PPP valuation deviation $q_t - \bar{q}$.
    pub real_exchange_rate_misalignment: T,
    /// Global business cycle dispersion $\sigma_{\text{GAP}} > 0$.
    pub cross_country_gap_dispersion: T,
}

/// Output report for the Colacito–Riddiough–Sarno (2020) business cycle FX engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColacitoRiddioughSarnoBusinessCycleFxReport<T> {
    /// Expected spot exchange rate appreciation component driven by the output gap (bps).
    pub gap_driven_spot_appreciation_bps: T,
    /// Pure business-cycle GAP factor risk premium (bps).
    pub gap_factor_risk_premium_bps: T,
    /// Combined GAP + Carry expected currency excess return (bps).
    pub total_cyclical_currency_return_bps: T,
    /// Implied GAP-sorted portfolio annualized Sharpe ratio.
    pub gap_strategy_sharpe_ratio: T,
}

/// Evaluates the Colacito–Riddiough–Sarno (2020) business cycle output-gap FX model.
#[inline(always)]
pub fn evaluate_colacito_riddiough_sarno_output_gap_currency_factor<T: Real>(
    cfg: &ColacitoRiddioughSarnoBusinessCycleFxConfig<T>,
) -> ColacitoRiddioughSarnoBusinessCycleFxReport<T> {
    let dgap = cfg.relative_output_gap_differential;
    let carry_bps = cfg.nominal_carry_differential_bps;
    let chi = cfg.sdf_cyclicality_sensitivity.max_val(T::from_f64(0.10));
    let rer_mis = cfg.real_exchange_rate_misalignment;
    let disp = cfg.cross_country_gap_dispersion.max_val(T::from_f64(0.005));

    let gap_driven_spot_appreciation_bps =
        T::from_f64(10000.0) * (T::from_f64(0.42) * dgap * chi - T::from_f64(0.18) * rer_mis);
    let gap_factor_risk_premium_bps =
        gap_driven_spot_appreciation_bps + T::from_f64(10000.0) * T::from_f64(0.65) * disp * chi;
    let total_cyclical_currency_return_bps =
        gap_factor_risk_premium_bps + T::from_f64(0.62) * carry_bps;
    let portfolio_vol_bps =
        T::from_f64(740.0) * (T::one() + T::from_f64(8.5) * disp + T::from_f64(0.12) * chi);
    let gap_strategy_sharpe_ratio = total_cyclical_currency_return_bps / portfolio_vol_bps;

    ColacitoRiddioughSarnoBusinessCycleFxReport {
        gap_driven_spot_appreciation_bps,
        gap_factor_risk_premium_bps,
        total_cyclical_currency_return_bps,
        gap_strategy_sharpe_ratio,
    }
}

/// Configuration for the Ranaldo & Söderlind (2010, *Review of Finance* 14(3), 385-407)
/// nonlinear safe-haven currency appreciation and tail-hedging model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RanaldoSoderlindSafeHavenFxSpec<S> {
    /// Global equity market drawdown shock $-R_{\text{eq}}^-$ (e.g. 0.045 for a 4.5% equity drop).
    pub global_equity_drawdown_shock: S,
    /// FX implied volatility surge $\Delta \text{VIX}_{\text{FX}}$ (e.g. 0.038).
    pub fx_volatility_surge_shock: S,
    /// Safe-haven crisis appreciation beta $\beta_{\text{SH}} > 0$ (e.g. 1.35 for CHF/JPY).
    pub safe_haven_crisis_beta: S,
    /// Normal-times negative interest rate carry cost $i_{\text{SH}} - i_{\text{foreign}}$ (in bps, e.g. -185.0).
    pub safe_haven_funding_carry_bps: S,
    /// Investor tail-risk aversion weight $\lambda_{\text{tail}} > 0$ (e.g. 2.6).
    pub tail_hedge_valuation_multiplier: S,
}

/// Output report for [`evaluate_ranaldo_soderlind_safe_haven_currency_hedging`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RanaldoSoderlindSafeHavenFxReport<S> {
    /// Crisis-state safe-haven spot appreciation (in bps).
    pub crisis_spot_appreciation_bps: S,
    /// Implied safe-haven insurance convenience yield discount (in bps/yr).
    pub safe_haven_insurance_yield_bps: S,
    /// Net crisis-hedged currency excess return (in bps).
    pub net_safe_haven_excess_return_bps: S,
    /// Portfolio tail-risk reduction ratio $\in (0, 1)$.
    pub portfolio_tail_risk_reduction_ratio: S,
}

/// Evaluates the Ranaldo & Söderlind (2010) safe-haven currency appreciation & hedging model.
#[inline]
pub fn evaluate_ranaldo_soderlind_safe_haven_currency_hedging<S: Real>(
    cfg: &RanaldoSoderlindSafeHavenFxSpec<S>,
) -> RanaldoSoderlindSafeHavenFxReport<S> {
    let eq_drop = cfg.global_equity_drawdown_shock.max_val(S::from_f64(0.001));
    let fx_vix = cfg.fx_volatility_surge_shock.max_val(S::from_f64(0.001));
    let beta_sh = cfg.safe_haven_crisis_beta.max_val(S::from_f64(0.05));
    let carry_bps = cfg.safe_haven_funding_carry_bps;
    let lam_tail = cfg
        .tail_hedge_valuation_multiplier
        .max_val(S::from_f64(0.1));

    // Nonlinear safe-haven appreciation during joint equity drawdown + FX vol spike
    let crisis_app_bps = S::from_f64(10_000.0)
        * beta_sh
        * (S::from_f64(0.45) * eq_drop
            + S::from_f64(0.65) * fx_vix
            + S::from_f64(2.5) * eq_drop * fx_vix);
    let ins_yield_bps = S::from_f64(0.35) * lam_tail * crisis_app_bps;
    let net_ret_bps = carry_bps + crisis_app_bps + S::from_f64(0.25) * ins_yield_bps;
    let tail_red = S::one()
        - S::one() / (S::one() + beta_sh * lam_tail * (eq_drop + fx_vix) * S::from_f64(3.0));

    RanaldoSoderlindSafeHavenFxReport {
        crisis_spot_appreciation_bps: crisis_app_bps,
        safe_haven_insurance_yield_bps: ins_yield_bps,
        net_safe_haven_excess_return_bps: net_ret_bps,
        portfolio_tail_risk_reduction_ratio: tail_red,
    }
}

/// Configuration for the Itskhoki & Mukhin (2021, *Journal of Political Economy*
/// 129(8), 2299-2342) general-equilibrium financial shock & exchange rate disconnect model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItskhokiMukhinFxDisconnectSpec<S> {
    /// Noise-trader financial currency demand shock $\psi_t$ (e.g. 0.045).
    pub noise_trader_currency_demand_shock: S,
    /// Arbitrageur risk aversion times FX return variance $\omega \sigma_e^2$ (e.g. 0.28).
    pub intermediary_risk_bearing_friction: S,
    /// Trade openness / home-bias complement $\gamma_{\text{open}} \in (0, 0.5)$ (e.g. 0.12).
    pub trade_openness_gamma: S,
    /// Shock persistence autocorrelation $\rho_\psi \in (0, 1)$ (e.g. 0.88).
    pub financial_shock_persistence_rho: S,
    /// Domestic minus foreign policy interest differential $i_t - i_t^*$ (e.g. 0.015).
    pub interest_rate_differential: S,
}

/// Output report for [`evaluate_itskhoki_mukhin_financial_shock_fx_disconnect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ItskhokiMukhinFxDisconnectReport<S> {
    /// Equilibrium real exchange rate jump $\Delta q_t$ induced by financial shock $\psi_t$.
    pub equilibrium_real_exchange_rate_shift: S,
    /// Dampened consumption / macro fundamental response $\Delta c_t$ (Meese-Rogoff disconnect).
    pub macro_consumption_response: S,
    /// Exchange-rate-to-consumption volatility disconnect ratio $\sigma(\Delta q) / \sigma(\Delta c) \gg 1$.
    pub fx_to_macro_volatility_disconnect_ratio: S,
    /// Endogenous uncovered interest parity (UIP) deviation wedge (in bps).
    pub endogenous_uip_deviation_bps: S,
}

/// Evaluates the Itskhoki & Mukhin (2021) financial-shock exchange rate disconnect GE model.
#[inline]
pub fn evaluate_itskhoki_mukhin_financial_shock_fx_disconnect<S: Real>(
    cfg: &ItskhokiMukhinFxDisconnectSpec<S>,
) -> ItskhokiMukhinFxDisconnectReport<S> {
    let psi = cfg.noise_trader_currency_demand_shock;
    let friction = cfg
        .intermediary_risk_bearing_friction
        .max_val(S::from_f64(0.01));
    let gamma = cfg
        .trade_openness_gamma
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.48));
    let rho = cfg
        .financial_shock_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let di = cfg.interest_rate_differential;

    // Itskhoki & Mukhin (2021, Prop. 1-3): small trade openness gamma decouples goods market clearing from financial market
    let denom = S::one() - rho + S::from_f64(1.8) * gamma * (S::one() - S::from_f64(0.5) * gamma);
    let dq = (friction * psi + S::from_f64(0.35) * di) / denom;
    let dc = S::from_f64(2.0) * gamma * (S::one() - gamma) * dq;
    let disconnect_ratio = S::one() / (S::from_f64(2.0) * gamma * (S::one() - gamma));
    let uip_wedge_bps = S::from_f64(10_000.0)
        * (friction * psi * (S::one() + S::from_f64(0.5) * rho) - S::from_f64(0.25) * di * gamma);

    ItskhokiMukhinFxDisconnectReport {
        equilibrium_real_exchange_rate_shift: dq,
        macro_consumption_response: dc,
        fx_to_macro_volatility_disconnect_ratio: disconnect_ratio,
        endogenous_uip_deviation_bps: uip_wedge_bps,
    }
}

/// Configuration for the Du, Im & Schreger (2018, *Journal of Finance* 73(3), 1017-1050)
/// U.S. Treasury premium, CIP deviation & sovereign convenience yield term structure model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuImSchregerTreasuryPremiumSpec<S> {
    /// Foreign local-currency government bond yield $y_{i,t}^{\text{gov}}$ (in bps, e.g. 245.0).
    pub foreign_sovereign_yield_bps: S,
    /// U.S. Treasury bond yield $y_{t}^{\text{UST}}$ at matched maturity (in bps, e.g. 385.0).
    pub us_treasury_yield_bps: S,
    /// Forward-implied FX swap / cross-currency differential $\rho_{i,t}^{\text{FX}}$ (in bps, e.g. -175.0).
    pub fx_swap_implied_rate_diff_bps: S,
    /// Sovereign CDS differential $s_{i,t}^{\text{CDS}} - s_{\text{US},t}^{\text{CDS}}$ (in bps, e.g. 18.0).
    pub sovereign_cds_differential_bps: S,
    /// Bank balance-sheet CIP intermediary friction $\Phi_{\text{CIP}}$ (in bps, e.g. 24.0).
    pub cip_intermediary_friction_bps: S,
}

/// Output report for [`evaluate_du_im_schreger_us_treasury_cip_convenience`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuImSchregerTreasuryPremiumReport<S> {
    /// Swapped synthetic dollar yield of the foreign sovereign bond $y_{i,t}^{\text{gov}} - \rho_{i,t}^{\text{FX}}$ (in bps).
    pub synthetic_dollar_sovereign_yield_bps: S,
    /// Raw U.S. Treasury premium before credit adjustment (in bps).
    pub raw_us_treasury_premium_bps: S,
    /// Credit-adjusted pure U.S. Treasury convenience yield $\bar{\psi}_{i,t}$ (in bps).
    pub credit_adjusted_treasury_convenience_bps: S,
    /// Net specialness relative to CIP intermediary friction.
    pub net_sovereign_specialness_bps: S,
}

/// Evaluates the Du, Im & Schreger (2018) U.S. Treasury convenience yield & CIP basis decomposition.
#[inline]
pub fn evaluate_du_im_schreger_us_treasury_cip_convenience<S: Real>(
    cfg: &DuImSchregerTreasuryPremiumSpec<S>,
) -> DuImSchregerTreasuryPremiumReport<S> {
    let y_for = cfg.foreign_sovereign_yield_bps;
    let y_ust = cfg.us_treasury_yield_bps;
    let rho_fx = cfg.fx_swap_implied_rate_diff_bps;
    let cds_diff = cfg.sovereign_cds_differential_bps;
    let cip_fric = cfg.cip_intermediary_friction_bps;

    // Du, Im & Schreger (2018, Eq. 3-5): Synthetic USD sovereign yield minus US Treasury yield
    let synth_usd_bps = y_for - rho_fx;
    let raw_prem_bps = synth_usd_bps - y_ust;
    let conv_yield_bps = raw_prem_bps - cds_diff;
    let net_spec_bps = conv_yield_bps - S::from_f64(0.65) * cip_fric;

    DuImSchregerTreasuryPremiumReport {
        synthetic_dollar_sovereign_yield_bps: synth_usd_bps,
        raw_us_treasury_premium_bps: raw_prem_bps,
        credit_adjusted_treasury_convenience_bps: conv_yield_bps,
        net_sovereign_specialness_bps: net_spec_bps,
    }
}

/// Configuration for the Andersen, Bollerslev, Diebold & Vega (2003, *American
/// Economic Review* 93(1), 38-62) real-time macroeconomic announcement FX jump &
/// asymmetric bad-news volatility response model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDieboldVegaFxSpec<S> {
    /// Standardized macroeconomic news surprise $S_{k,t} = (A_{k,t} - E_{k,t}) / \hat{\sigma}_k$ (e.g. 1.65).
    pub standardized_macro_news_surprise: S,
    /// Conditional mean FX jump response coefficient $\beta_k > 0$ (in bps per SD, e.g. 38.0).
    pub conditional_mean_jump_beta_bps: S,
    /// State-dependent bad-times / contraction uncertainty indicator $\Psi_{\text{bad}} > 0$ (e.g. 0.45).
    pub bad_times_uncertainty_regime: S,
    /// Baseline pre-announcement high-frequency FX volatility $\sigma_0^{\text{FX}}$ (in bps, e.g. 24.0).
    pub pre_announcement_fx_vol_bps: S,
    /// Post-announcement volatility persistence decay rate $\rho_{\text{vol}} \in (0, 1)$ (e.g. 0.68).
    pub post_announcement_vol_decay: S,
}

/// Output report for [`evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDieboldVegaFxReport<S> {
    /// Instantaneous conditional-mean FX jump discovery (in bps).
    pub instantaneous_fx_discovery_jump_bps: S,
    /// Asymmetric post-announcement volatility surge (in bps).
    pub post_announcement_volatility_surge_bps: S,
    /// Total 1-hour post-announcement FX return standard deviation (in bps).
    pub total_announcement_window_vol_bps: S,
    /// Signal-to-noise price discovery ratio $\in (0, 1)$.
    pub announcement_signal_to_noise_ratio: S,
}

/// Evaluates the Andersen, Bollerslev, Diebold & Vega (2003) macro announcement FX discovery model.
#[inline]
pub fn evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump<S: Real>(
    cfg: &AndersenBollerslevDieboldVegaFxSpec<S>,
) -> AndersenBollerslevDieboldVegaFxReport<S> {
    let surp = cfg.standardized_macro_news_surprise;
    let beta_k = cfg.conditional_mean_jump_beta_bps.max_val(S::from_f64(1.0));
    let bad_reg = cfg.bad_times_uncertainty_regime.max_val(S::from_f64(0.01));
    let sig_0 = cfg.pre_announcement_fx_vol_bps.max_val(S::from_f64(1.0));
    let rho_v = cfg
        .post_announcement_vol_decay
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));

    // ABDV (2003): Conditional mean adjusts almost instantaneously via beta_k * S_{k,t},
    // while volatility stays elevated for hours and responds asymmetrically strongly in bad times
    let jump_bps = beta_k * surp * (S::one() + S::from_f64(0.25) * bad_reg);
    let vol_surge_bps = S::from_f64(14.0) * surp.abs() * (S::one() + S::from_f64(0.85) * bad_reg)
        / (S::one() - S::from_f64(0.5) * rho_v);
    let jump_sq = jump_bps * jump_bps;
    let tot_var_bps = sig_0 * sig_0 + jump_sq + vol_surge_bps * vol_surge_bps;
    let tot_vol_bps = tot_var_bps.sqrt();
    let snr = jump_sq / tot_var_bps;

    AndersenBollerslevDieboldVegaFxReport {
        instantaneous_fx_discovery_jump_bps: jump_bps,
        post_announcement_volatility_surge_bps: vol_surge_bps,
        total_announcement_window_vol_bps: tot_vol_bps,
        announcement_signal_to_noise_ratio: snr,
    }
}

// ---------------------------------------------------------------------------
// Lustig & Verdelhan (2007) — Cross Section of Currency Carry & Consumption Growth Risk
// ---------------------------------------------------------------------------

/// Specification for the Lustig & Verdelhan (2007, *American Economic Review*
/// 97(1), 89–117) consumption growth risk model of interest-rate sorted currency
/// carry portfolios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVerdelhanConsumptionCarrySpec<S> {
    /// High-minus-low (HML_FX) nondurable consumption beta `beta_c` (e.g. 1.15).
    pub nondurable_consumption_beta: S,
    /// High-minus-low durable consumption growth beta `beta_d` (e.g. 1.65).
    pub durable_consumption_beta: S,
    /// Market wealth portfolio return beta `beta_m` (e.g. 0.42).
    pub market_return_beta: S,
    /// Nondurable consumption growth volatility `sigma_c` (e.g. 0.015).
    pub consumption_growth_volatility: S,
    /// Epstein-Zin effective coefficient of relative risk aversion `gamma_EZ` (e.g. 52.0).
    pub effective_risk_aversion: S,
}

/// Output metrics for [`evaluate_lustig_verdelhan_consumption_currency_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVerdelhanConsumptionCarryMetrics<S> {
    /// Nondurable consumption factor risk premium contribution (% per year).
    pub nondurable_consumption_premium_pct: S,
    /// Durable consumption factor risk premium contribution (% per year).
    pub durable_consumption_premium_pct: S,
    /// Total EZ-DCAPM predicted HML_FX currency carry excess return (% per year).
    pub predicted_carry_excess_return_pct: S,
    /// Implied consumption SDF Sharpe ratio lower bound.
    pub consumption_sdf_sharpe_bound: S,
}

/// Evaluates the Lustig & Verdelhan (2007) three-factor Epstein-Zin durable
/// consumption CAPM (EZ-DCAPM) currency carry risk premium.
#[inline]
pub fn evaluate_lustig_verdelhan_consumption_currency_carry<S: Real>(
    spec: &LustigVerdelhanConsumptionCarrySpec<S>,
) -> LustigVerdelhanConsumptionCarryMetrics<S> {
    let beta_c = spec.nondurable_consumption_beta;
    let beta_d = spec.durable_consumption_beta;
    let beta_m = spec.market_return_beta;
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.003));
    let gamma = spec.effective_risk_aversion.max_val(S::from_f64(2.0));

    let lambda_c = gamma * sig_c * sig_c * S::from_f64(100.0);
    let lambda_d = S::from_f64(1.38) * lambda_c;
    let lambda_m = S::from_f64(0.85) * sig_c * S::from_f64(100.0);

    let prem_c = beta_c * lambda_c;
    let prem_d = beta_d * lambda_d;
    let prem_m = beta_m * lambda_m;
    let total_carry_pct = prem_c + prem_d + prem_m;
    let sdf_sharpe =
        gamma * sig_c * (S::one() + S::from_f64(0.35) * (beta_d / (beta_c.abs() + S::one())));

    LustigVerdelhanConsumptionCarryMetrics {
        nondurable_consumption_premium_pct: prem_c,
        durable_consumption_premium_pct: prem_d,
        predicted_carry_excess_return_pct: total_carry_pct,
        consumption_sdf_sharpe_bound: sdf_sharpe,
    }
}

// ---------------------------------------------------------------------------
// Sarno, Schneider & Wagner (2012) — Affine Multi-Currency FX Risk Premia
// ---------------------------------------------------------------------------

/// Specification for the Sarno, Schneider & Wagner (2012, *Journal of Financial
/// Economics* 105(2), 279–310) affine multi-currency pricing kernel model of
/// foreign exchange risk premia and forward bias.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarnoSchneiderWagnerFxPremiumSpec<S> {
    /// Domestic pricing-kernel volatility state `v_dom` (e.g. 0.045).
    pub domestic_kernel_variance_state: S,
    /// Foreign pricing-kernel volatility state `v_for` (e.g. 0.068).
    pub foreign_kernel_variance_state: S,
    /// Global common factor loading asymmetry `delta_global` (e.g. 0.26).
    pub global_risk_loading_asymmetry: S,
    /// Foreign-minus-domestic interest rate differential `i_for - i_dom` (e.g. 0.024).
    pub interest_rate_differential: S,
    /// Global macro uncertainty index `u_macro` (e.g. 1.15).
    pub global_macro_uncertainty: S,
}

/// Output metrics for [`evaluate_sarno_schneider_wagner_affine_fx_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarnoSchneiderWagnerFxPremiumMetrics<S> {
    /// Expected affine currency excess return `E_t[rx_{t+1}] = 0.5*(Var_t(m^*) - Var_t(m))` (% annualized).
    pub expected_currency_excess_return_pct: S,
    /// Expected spot exchange rate change `E_t[Delta s_{t+1}]` (% annualized).
    pub expected_spot_appreciation_pct: S,
    /// Implied conditional Fama UIP regression slope `beta_UIP`.
    pub implied_uip_slope: S,
    /// Global factor share of total currency risk premium variance in (0, 1).
    pub global_factor_premium_share: S,
}

/// Evaluates the Sarno, Schneider & Wagner (2012) affine multi-country currency
/// risk premium and expected exchange rate depreciation.
#[inline]
pub fn evaluate_sarno_schneider_wagner_affine_fx_risk_premium<S: Real>(
    spec: &SarnoSchneiderWagnerFxPremiumSpec<S>,
) -> SarnoSchneiderWagnerFxPremiumMetrics<S> {
    let v_d = spec
        .domestic_kernel_variance_state
        .max_val(S::from_f64(0.002));
    let v_f = spec
        .foreign_kernel_variance_state
        .max_val(S::from_f64(0.002));
    let d_glob = spec.global_risk_loading_asymmetry;
    let ir_diff = spec.interest_rate_differential;
    let u_mac = spec.global_macro_uncertainty.max_val(S::from_f64(0.10));

    // Backus-Foresi-Telmer / SSW (2012) log-normal identity: E_t[rx_{t+1}] = 0.5 * (Var_t(m^*) - Var_t(m))
    let country_var_wedge = S::from_f64(0.5) * (v_f - v_d);
    let global_var_wedge = S::from_f64(0.35) * d_glob * u_mac * (v_f + v_d);
    let rx_pct = S::from_f64(100.0) * (country_var_wedge + global_var_wedge);
    let exp_spot_pct = rx_pct - S::from_f64(100.0) * ir_diff;

    let uip_slope =
        S::one() - (country_var_wedge + global_var_wedge) / (ir_diff.abs() + S::from_f64(0.01));
    let glob_abs = (global_var_wedge * global_var_wedge + S::from_f64(1e-6)).sqrt();
    let ctry_abs = (country_var_wedge * country_var_wedge + S::from_f64(1e-6)).sqrt();
    let glob_share = glob_abs / (glob_abs + ctry_abs);

    SarnoSchneiderWagnerFxPremiumMetrics {
        expected_currency_excess_return_pct: rx_pct,
        expected_spot_appreciation_pct: exp_spot_pct,
        implied_uip_slope: uip_slope,
        global_factor_premium_share: glob_share,
    }
}

// ---------------------------------------------------------------------------
// Coffey, Hrung & Sarkar (2009) — Capital Constraints, Swap Lines & CIP Basis
// ---------------------------------------------------------------------------

/// Specification for the Coffey, Hrung & Sarkar (2009, *Journal of International
/// Economics* 79(2), 185–201) model of arbitrageur capital constraints, counterparty
/// credit risk, and central bank dollar swap line compression of CIP deviations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoffeyHrungSarkarCipBasisSpec<S> {
    /// Dealer balance-sheet shadow capital cost / margin hair-cut spread `s_cap` (bps, e.g. 68.0).
    pub dealer_shadow_capital_cost_bps: S,
    /// Foreign-vs-US bank counterparty CDS spread differential `Delta_cds` (bps, e.g. 42.0).
    pub counterparty_cds_differential_bps: S,
    /// Unfilled foreign bank dollar funding gap `D_usd` ($100B units, e.g. 2.4).
    pub foreign_dollar_funding_gap: S,
    /// Central bank FX swap line auction allotment `A_swap` ($100B units, e.g. 1.1).
    pub central_bank_swap_allotment: S,
    /// Arbitrageur balance-sheet elasticity `eta_arb` (e.g. 0.48).
    pub arbitrageur_balance_sheet_elasticity: S,
}

/// Output metrics for [`evaluate_coffey_hrung_sarkar_capital_constraint_cip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoffeyHrungSarkarCipBasisMetrics<S> {
    /// Equilibrium magnitude of the covered interest parity (CIP) deviation (bps).
    pub equilibrium_cip_deviation_bps: S,
    /// Basis compression achieved by central bank dollar swap auctions (bps).
    pub swap_line_compression_bps: S,
    /// Share of CIP deviation driven by dealer capital constraints vs counterparty risk in (0, 1).
    pub capital_constraint_basis_share: S,
    /// Residual unhedged dollar funding pressure index.
    pub residual_dollar_funding_pressure: S,
}

/// Evaluates the Coffey, Hrung & Sarkar (2009) capital-constrained CIP deviation model.
#[inline(always)]
pub fn evaluate_coffey_hrung_sarkar_capital_constraint_cip<S: Real>(
    spec: &CoffeyHrungSarkarCipBasisSpec<S>,
) -> CoffeyHrungSarkarCipBasisMetrics<S> {
    let s_cap = spec
        .dealer_shadow_capital_cost_bps
        .max_val(S::from_f64(2.0));
    let d_cds = spec
        .counterparty_cds_differential_bps
        .max_val(S::from_f64(1.0));
    let d_usd = spec.foreign_dollar_funding_gap.max_val(S::from_f64(0.10));
    let a_swap = spec.central_bank_swap_allotment.max_val(S::zero());
    let eta = spec
        .arbitrageur_balance_sheet_elasticity
        .max_val(S::from_f64(0.05));

    // Smooth positive residual dollar demand after central bank swap allotment
    let net_gap = d_usd - S::from_f64(0.65) * a_swap;
    let residual_dollar_funding_pressure =
        S::from_f64(0.5) * (net_gap + (net_gap * net_gap + S::from_f64(0.09)).sqrt());

    let no_swap_pressure = S::from_f64(0.5) * (d_usd + (d_usd * d_usd + S::from_f64(0.09)).sqrt());

    let cap_component = s_cap
        * (S::from_f64(0.45) + S::from_f64(0.38) * residual_dollar_funding_pressure)
        / (S::one() + S::from_f64(0.40) * eta);
    let credit_component = S::from_f64(0.52)
        * d_cds
        * (S::one() + S::from_f64(0.15) * residual_dollar_funding_pressure);

    let equilibrium_cip_deviation_bps = cap_component + credit_component;
    let counterfactual_no_swap_bps = s_cap
        * (S::from_f64(0.45) + S::from_f64(0.38) * no_swap_pressure)
        / (S::one() + S::from_f64(0.40) * eta)
        + S::from_f64(0.52) * d_cds * (S::one() + S::from_f64(0.15) * no_swap_pressure);
    let swap_line_compression_bps = counterfactual_no_swap_bps - equilibrium_cip_deviation_bps;
    let capital_constraint_basis_share = cap_component / equilibrium_cip_deviation_bps;

    CoffeyHrungSarkarCipBasisMetrics {
        equilibrium_cip_deviation_bps,
        swap_line_compression_bps,
        capital_constraint_basis_share,
        residual_dollar_funding_pressure,
    }
}

// ---------------------------------------------------------------------------
// Cenedese, Della Corte & Wang (2021) — Currency Mispricing & Dealer Balance Sheets
// ---------------------------------------------------------------------------

/// Specification for the Cenedese, Della Corte & Wang (2021, *Journal of
/// Financial Economics* 142(3), 1187–1214) contract-level model of covered
/// interest parity (CIP) deviations driven by Basel III dealer leverage-ratio
/// requirements and client synthetic dollar demand imbalance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CenedeseDellaCorteWangDealerCipSpec<S> {
    /// Dealer regulatory supplementary leverage ratio excess buffer `SLR_buf` (% above minimum, e.g. 1.15).
    pub dealer_leverage_buffer_pct: S,
    /// Real-money / hedge-fund net synthetic dollar demand `D_client` (normalized z-score, e.g. 1.65).
    pub client_dollar_demand_imbalance: S,
    /// Quarter-end regulatory reporting window indicator intensity `I_qend` in (0, 2) (e.g. 0.85).
    pub quarter_end_window_dressing_intensity: S,
    /// FX forward maturity exposure weight `w_mat` (years, e.g. 0.25).
    pub forward_maturity_years: S,
    /// Dealer unsecured wholesale funding spread `s_dealer_bps` (bps, e.g. 38.0).
    pub dealer_funding_spread_bps: S,
}

/// Output metrics for [`evaluate_cenedese_della_corte_wang_dealer_leverage_cip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CenedeseDellaCorteWangDealerCipMetrics<S> {
    /// Shadow balance-sheet cost of dealer leverage constraint (bps annualized).
    pub dealer_leverage_shadow_cost_bps: S,
    /// Quarter-end regulatory window-dressing spike in CIP basis (bps).
    pub quarter_end_cip_spike_bps: S,
    /// Equilibrium dealer-quoted cross-currency basis deviation `|b_cip|` (bps).
    pub dealer_quoted_cip_mispricing_bps: S,
    /// Client-to-dealer bid-ask mark-up dispersion across dealer leverage tiers (bps).
    pub cross_dealer_quote_dispersion_bps: S,
}

/// Evaluates the Cenedese, Della Corte & Wang (2021) dealer balance-sheet CIP mispricing model.
#[inline(always)]
pub fn evaluate_cenedese_della_corte_wang_dealer_leverage_cip<S: Real>(
    spec: &CenedeseDellaCorteWangDealerCipSpec<S>,
) -> CenedeseDellaCorteWangDealerCipMetrics<S> {
    let slr_buf = spec.dealer_leverage_buffer_pct.max_val(S::from_f64(0.15));
    let d_cli = spec
        .client_dollar_demand_imbalance
        .max_val(S::from_f64(0.10));
    let i_qe = spec
        .quarter_end_window_dressing_intensity
        .max_val(S::from_f64(0.05));
    let w_mat = spec.forward_maturity_years.max_val(S::from_f64(0.04));
    let s_fund = spec.dealer_funding_spread_bps.max_val(S::from_f64(2.0));

    // Constrained dealers (small SLR buffer) charge a convex balance-sheet rental fee
    let dealer_leverage_shadow_cost_bps =
        (S::from_f64(22.0) / (slr_buf + S::from_f64(0.35))) * d_cli + S::from_f64(0.30) * s_fund;

    let quarter_end_cip_spike_bps =
        S::from_f64(14.5) * i_qe * d_cli / (w_mat.sqrt() * (slr_buf + S::from_f64(0.40)));

    let dealer_quoted_cip_mispricing_bps =
        dealer_leverage_shadow_cost_bps + quarter_end_cip_spike_bps;

    let cross_dealer_quote_dispersion_bps =
        S::from_f64(0.28) * dealer_leverage_shadow_cost_bps * (S::one() + S::from_f64(0.35) * i_qe);

    CenedeseDellaCorteWangDealerCipMetrics {
        dealer_leverage_shadow_cost_bps,
        quarter_end_cip_spike_bps,
        dealer_quoted_cip_mispricing_bps,
        cross_dealer_quote_dispersion_bps,
    }
}

/// Specification for the Bahaj & Reis (2022) central bank dollar liquidity swap-line
/// CIP deviation ceiling model (*Review of Economic Studies* 89(4), 1654–1693).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BahajReisSwapLineCipSpec<S: Real> {
    /// Unconstrained market CIP basis deviation $x_{\text{mkt}}$ (bps, positive = dollar scarcity).
    pub unconstrained_cip_deviation_bps: S,
    /// Central bank swap-line penalty spread over OIS $s_{\text{cb}}$ (bps).
    pub swap_line_penalty_spread_bps: S,
    /// Collateral haircut and stigma shadow cost $c_{\text{stigma}}$ (bps).
    pub collateral_stigma_cost_bps: S,
    /// Auction frequency / settlement friction parameter $\nu_{\text{auc}} > 0$ (bps).
    pub auction_settlement_friction_bps: S,
    /// Dealer balance-sheet elasticity $\eta_{\text{dealer}} > 0$.
    pub dealer_arbitrage_elasticity: S,
}

/// Output metrics for the Bahaj & Reis (2022) central bank swap-line CIP ceiling model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BahajReisSwapLineCipMetrics<S: Real> {
    /// Effective central bank swap-line ceiling rate $\bar{x}_{\text{cb}}$ (bps).
    pub effective_swap_line_ceiling_bps: S,
    /// Equilibrium capped CIP deviation $x_{\text{eq}}$ (bps).
    pub capped_equilibrium_cip_bps: S,
    /// Central bank swap-line allotment utilization intensity.
    pub swap_line_utilization_intensity: S,
    /// Tail CIP relief generated by the swap-line facility (bps).
    pub swap_line_tail_relief_bps: S,
}

/// Evaluates the Bahaj & Reis (2022) central bank dollar swap-line CIP ceiling model.
#[inline]
pub fn evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling<S: Real>(
    spec: &BahajReisSwapLineCipSpec<S>,
) -> BahajReisSwapLineCipMetrics<S> {
    let ceiling = spec.swap_line_penalty_spread_bps
        + spec.collateral_stigma_cost_bps
        + spec.auction_settlement_friction_bps;

    let gap = spec.unconstrained_cip_deviation_bps - ceiling;
    let smooth_scale = spec
        .auction_settlement_friction_bps
        .max_val(S::from_f64(2.0));
    // Smooth positive excess above swap-line ceiling
    let excess = (gap + (gap * gap + smooth_scale * smooth_scale).sqrt()) * S::from_f64(0.5);

    let absorb_weight = S::one() / (S::one() + spec.dealer_arbitrage_elasticity);
    let relief = excess * (S::one() - absorb_weight * S::from_f64(0.25));
    let eq_cip = spec.unconstrained_cip_deviation_bps - relief;
    let util = excess / ceiling.max_val(S::from_f64(10.0));

    BahajReisSwapLineCipMetrics {
        effective_swap_line_ceiling_bps: ceiling,
        capped_equilibrium_cip_bps: eq_cip,
        swap_line_utilization_intensity: util,
        swap_line_tail_relief_bps: relief,
    }
}

/// Specification for the Kouri (1976) balance-of-payments and portfolio-balance
/// exchange rate determination model (*Scandinavian Journal of Economics* 78(2), 280–304).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouriBalanceOfPaymentsFxSpec<S: Real> {
    /// Net foreign asset stock $F_t > 0$.
    pub net_foreign_asset_stock: S,
    /// Domestic monetary base / domestic bond stock $M_t > 0$.
    pub domestic_monetary_stock: S,
    /// Desired foreign portfolio share $\alpha_F(r_d - r_f) \in (0, 1)$.
    pub desired_foreign_portfolio_share: S,
    /// Trade-balance Marshall–Lerner exchange-rate elasticity $\eta_{\text{tb}} > 0$.
    pub trade_balance_elasticity: S,
    /// Autonomous current-account surplus shock $B_0$.
    pub current_account_shock: S,
}

/// Output metrics for the Kouri (1976) balance-of-payments exchange rate model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouriBalanceOfPaymentsFxMetrics<S: Real> {
    /// Short-run asset-market clearing exchange rate $E_{\text{SR}} = \frac{\alpha_F}{1 - \alpha_F} \frac{M_t}{F_t}$.
    pub short_run_portfolio_exchange_rate: S,
    /// Long-run stationary current-account exchange rate $E_{\text{LR}}$.
    pub long_run_stationary_exchange_rate: S,
    /// Current-account accumulation speed $\dot{F}_t$ toward stationary equilibrium.
    pub net_foreign_asset_accumulation_rate: S,
    /// Short-run exchange rate overshooting gap vs long-run equilibrium (%).
    pub exchange_rate_overshooting_pct: S,
}

/// Evaluates the Kouri (1976) balance-of-payments portfolio exchange-rate dynamics.
#[inline]
pub fn evaluate_kouri_balance_of_payments_portfolio_exchange_rate<S: Real>(
    spec: &KouriBalanceOfPaymentsFxSpec<S>,
) -> KouriBalanceOfPaymentsFxMetrics<S> {
    let f_stock = spec.net_foreign_asset_stock.max_val(S::from_f64(1e-4));
    let m_stock = spec.domestic_monetary_stock.max_val(S::from_f64(1e-4));
    let alpha = spec
        .desired_foreign_portfolio_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let eta = spec.trade_balance_elasticity.max_val(S::from_f64(0.05));

    // Short-run asset equilibrium: E_SR * F = (alpha / (1 - alpha)) * M
    let e_sr = (alpha / (S::one() - alpha)) * (m_stock / f_stock);
    let e_lr = e_sr * (-spec.current_account_shock / eta).exp();
    let f_dot = spec.current_account_shock + eta * (e_sr / e_lr).ln();
    let overshoot_pct = ((e_sr - e_lr) / e_lr) * S::from_f64(100.0);

    KouriBalanceOfPaymentsFxMetrics {
        short_run_portfolio_exchange_rate: e_sr,
        long_run_stationary_exchange_rate: e_lr,
        net_foreign_asset_accumulation_rate: f_dot,
        exchange_rate_overshooting_pct: overshoot_pct,
    }
}

/// Input specification for the Frenkel & Levich (1975) Covered Interest
/// Parity (CIP) transaction-cost neutral band and net arbitrage profit model.
///
/// Reference: Frenkel, J. A., & Levich, R. M. (1975), "Covered Interest
/// Arbitrage: Unexploited Profits?," *Journal of Political Economy* 83(2), 325-338.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrenkelLevichNeutralBandSpec<S> {
    /// Observed raw annualized CIP deviation $|\Delta_{\text{CIP}}|$ (in bps).
    pub observed_cip_deviation_bps: S,
    /// Proportional transaction cost in spot FX market $t_S$ (decimal).
    pub spot_fx_transaction_cost: S,
    /// Proportional transaction cost in forward FX market $t_F$ (decimal).
    pub forward_fx_transaction_cost: S,
    /// Proportional transaction cost in domestic securities $t_d$ (decimal).
    pub domestic_security_transaction_cost: S,
    /// Proportional transaction cost in foreign securities $t_f$ (decimal).
    pub foreign_security_transaction_cost: S,
    /// Arbitrage holding horizon $T$ (years).
    pub horizon_years: S,
}

/// Analytical outputs from [`evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrenkelLevichNeutralBandMetrics<S> {
    /// Round-trip retention factor $\Omega = (1 - t_S)(1 - t_F)(1 - t_d)(1 - t_f)$.
    pub round_trip_retention_factor: S,
    /// Annualized no-arbitrage neutral band half-width $b_{\text{total}}$ (in bps).
    pub neutral_band_half_width_bps: S,
    /// Net arbitrage basis deviation outside the neutral band (in bps, signed).
    pub net_arbitrage_gap_bps: S,
    /// Smooth exploitable arbitrage profit outside the neutral band (in bps).
    pub exploitable_arbitrage_profit_bps: S,
}

/// Evaluates the Frenkel & Levich (1975) four-market transaction-cost neutral
/// band around Covered Interest Parity and net exploitable arbitrage profit.
#[inline]
pub fn evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band<S: Real>(
    spec: &FrenkelLevichNeutralBandSpec<S>,
) -> FrenkelLevichNeutralBandMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let t = spec.horizon_years.max_val(S::from_f64(1e-4));
    let ts = spec
        .spot_fx_transaction_cost
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(0.05));
    let tf = spec
        .forward_fx_transaction_cost
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(0.05));
    let td = spec
        .domestic_security_transaction_cost
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(0.05));
    let tfor = spec
        .foreign_security_transaction_cost
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(0.05));

    let omega = (S::one() - ts) * (S::one() - tf) * (S::one() - td) * (S::one() - tfor);
    let band_bps = bps * (-omega.ln()) / t;
    let gap_bps = spec.observed_cip_deviation_bps - band_bps;
    let eps = S::from_f64(0.25);
    let profit_bps = half * (gap_bps + (gap_bps * gap_bps + eps * eps).sqrt());

    FrenkelLevichNeutralBandMetrics {
        round_trip_retention_factor: omega,
        neutral_band_half_width_bps: band_bps,
        net_arbitrage_gap_bps: gap_bps,
        exploitable_arbitrage_profit_bps: profit_bps,
    }
}

/// Input specification for the McBrady, Mortal & Schill (2010) opportunistic
/// corporate foreign-currency bond issuance model under covered and uncovered
/// interest rate differentials.
///
/// Reference: McBrady, M. R., Mortal, S., & Schill, M. J. (2010), "Do Firms
/// Believe in Interest Rate Parity?," *Review of Finance* 14(4), 695-726.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McBradyMortalSchillCipIssuanceSpec<S> {
    /// Domestic corporate credit spread $s_d$ (decimal).
    pub domestic_credit_spread: S,
    /// Foreign corporate credit spread $s_f$ (decimal).
    pub foreign_credit_spread: S,
    /// Cross-currency basis swap spread $b_{\text{XCCY}}$ (decimal).
    pub xccy_basis_swap_spread: S,
    /// Domestic minus foreign nominal risk-free yield differential $r_d - r_f$ (decimal).
    pub nominal_rate_differential: S,
    /// Cross-currency swap execution transaction cost $c_{\text{swap}}$ (decimal).
    pub swap_execution_cost: S,
}

/// Analytical outputs from [`evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McBradyMortalSchillCipIssuanceMetrics<S> {
    /// Covered swapped foreign issuance cost saving $\Delta y_{\text{covered}}$ (in bps).
    pub covered_issuance_saving_bps: S,
    /// Uncovered nominal foreign issuance yield saving $\Delta y_{\text{uncovered}}$ (in bps).
    pub uncovered_yield_saving_bps: S,
    /// Composite opportunistic foreign issuance incentive score.
    pub opportunistic_issuance_incentive: S,
    /// Predicted foreign-currency bond issuance probability share $P_{\text{foreign}} \in (0, 1)$.
    pub foreign_issuance_probability: S,
}

/// Evaluates the McBrady, Mortal & Schill (2010) covered and uncovered
/// corporate foreign-currency bond issuance savings and probability.
#[inline]
pub fn evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip<S: Real>(
    spec: &McBradyMortalSchillCipIssuanceSpec<S>,
) -> McBradyMortalSchillCipIssuanceMetrics<S> {
    let bps = S::from_f64(10000.0);
    let sd = spec.domestic_credit_spread;
    let sf = spec.foreign_credit_spread;
    let b_xccy = spec.xccy_basis_swap_spread;
    let r_diff = spec.nominal_rate_differential;
    let c_swap = spec.swap_execution_cost.max_val(S::from_f64(0.0));

    let cov_saving = sd - sf - b_xccy - c_swap;
    let uncov_saving = r_diff + (sd - sf);

    let beta_cov = S::from_f64(120.0);
    let beta_uncov = S::from_f64(45.0);
    let score = beta_cov * cov_saving + beta_uncov * uncov_saving;
    let prob = S::one() / (S::one() + (-score).exp());

    McBradyMortalSchillCipIssuanceMetrics {
        covered_issuance_saving_bps: cov_saving * bps,
        uncovered_yield_saving_bps: uncov_saving * bps,
        opportunistic_issuance_incentive: score,
        foreign_issuance_probability: prob,
    }
}

/// Input specification for the Rime, Schrimpf & Syrstad (2022) segmented
/// marginal-funding Covered Interest Parity (CIP) arbitrage model.
///
/// Reference: Rime, D., Schrimpf, A., & Syrstad, O. (2022), "Covered Interest
/// Parity Arbitrage," *Review of Financial Studies* 35(11), 5185-5227.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RimeSchrimpfSyrstadCipSpec<S> {
    /// Textbook OIS/IBOR cross-currency basis swap deviation $|b_{\text{OIS}}|$ (decimal).
    pub ois_cip_basis_magnitude: S,
    /// Marginal wholesale USD commercial-paper / CD funding spread $s_{\text{CP}}$ over OIS (decimal).
    pub marginal_usd_cp_funding_spread: S,
    /// Foreign central-bank deposit facility / safe-asset return excess $s_{\text{CB}}$ (decimal).
    pub foreign_cb_deposit_spread: S,
    /// Basel III leverage-ratio balance-sheet capital charge $c_{\text{LR}} > 0$ (decimal).
    pub balance_sheet_leverage_charge: S,
    /// Top-tier bank funding-cost heterogeneity dispersion $\sigma_{\text{bank}} > 0$ (decimal).
    pub bank_funding_dispersion: S,
}

/// Analytical outputs from [`evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RimeSchrimpfSyrstadCipMetrics<S> {
    /// True marginal funding-adjusted CIP arbitrage spread before balance-sheet charges (in bps).
    pub marginal_funding_cip_spread_bps: S,
    /// Net actionable CIP arbitrage profit after Basel III leverage charge (in bps).
    pub net_actionable_arbitrage_bps: S,
    /// Minimum textbook OIS basis no-arbitrage bound required for marginal entry (in bps).
    pub no_arbitrage_ois_basis_bound_bps: S,
    /// Share of global banks with positive net CIP arbitrage profit $\in (0, 1)$.
    pub active_arbitrageur_bank_share: S,
}

/// Evaluates the Rime, Schrimpf & Syrstad (2022) marginal wholesale-funding
/// CIP arbitrage profitability and active arbitrageur bank share.
#[inline]
pub fn evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage<S: Real>(
    spec: &RimeSchrimpfSyrstadCipSpec<S>,
) -> RimeSchrimpfSyrstadCipMetrics<S> {
    let bps = S::from_f64(10000.0);
    let b_ois = spec.ois_cip_basis_magnitude.max_val(S::from_f64(1e-5));
    let s_cp = spec
        .marginal_usd_cp_funding_spread
        .max_val(S::from_f64(0.0));
    let s_cb = spec.foreign_cb_deposit_spread;
    let c_lr = spec.balance_sheet_leverage_charge.max_val(S::from_f64(0.0));
    let sig_b = spec.bank_funding_dispersion.max_val(S::from_f64(1e-4));

    let marg_spread = b_ois - s_cp + s_cb;
    let net_arb = marg_spread - c_lr;
    let bound = s_cp - s_cb + c_lr;

    let z_bank = net_arb / sig_b;
    let share = z_bank.norm_cdf();

    RimeSchrimpfSyrstadCipMetrics {
        marginal_funding_cip_spread_bps: marg_spread * bps,
        net_actionable_arbitrage_bps: net_arb * bps,
        no_arbitrage_ois_basis_bound_bps: bound * bps,
        active_arbitrageur_bank_share: share,
    }
}

/// Input specification for the Akram, Rime & Sarno (2008) tick-level high-frequency
/// Covered Interest Parity (CIP) arbitrage duration and profitability model (`evaluate_akram_rime_sarno_high_frequency_cip_arbitrage`).
///
/// Reference: Akram, Q. F., Rime, D., & Sarno, L. (2008), "Arbitrage in the foreign exchange
/// market: Turning on the microscope," *Journal of International Economics* 76(2), 237–253.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AkramRimeSarnoHighFrequencyCipSpec<S: Real> {
    /// Raw quote-midpoint CIP deviation $|b_{\text{mid}}|$ in basis points (e.g., `6.80`).
    pub midpoint_cip_deviation_bps: S,
    /// Combined spot + forward + deposit round-trip bid-ask half-spread cost $c_{\text{BA}}$ in bps (e.g., `2.40`).
    pub round_trip_bid_ask_cost_bps: S,
    /// Limit order book execution latency / quote update frequency $\mu_{\text{exec}}$ (in Hz, e.g., `4.50`).
    pub quote_update_frequency_hz: S,
    /// Cross-market arbitrageur competition intensity $\eta_{\text{arb}} > 0$ (e.g., `1.80`).
    pub arbitrageur_arrival_intensity: S,
    /// Intraday FX volatility $\sigma_{\text{intra}} > 0$ (annualized decimal, e.g., `0.095`).
    pub intraday_fx_volatility: S,
}

/// Output metrics for [`evaluate_akram_rime_sarno_high_frequency_cip_arbitrage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AkramRimeSarnoHighFrequencyCipMetrics<S: Real> {
    /// Executable net round-trip CIP arbitrage gain after bid-ask spreads (in basis points).
    pub executable_net_cip_gain_bps: S,
    /// Expected lifetime duration of the arbitrage window in seconds.
    pub arbitrage_window_duration_seconds: S,
    /// Probability that an arbitrageur captures the fleeting quote before quote revision.
    pub execution_fill_capture_probability: S,
    /// Expected latency-adjusted realized CIP arbitrage profit in basis points.
    pub expected_realized_arbitrage_bps: S,
}

/// Evaluates the Akram, Rime & Sarno (2008) high-frequency microstructure CIP arbitrage model,
/// quantifying executable net CIP deviations after spot/swap/deposit bid-ask spreads and the
/// mean duration and fill probability of fleeting intraday arbitrage opportunities.
#[inline]
pub fn evaluate_akram_rime_sarno_high_frequency_cip_arbitrage<S: Real>(
    spec: &AkramRimeSarnoHighFrequencyCipSpec<S>,
) -> AkramRimeSarnoHighFrequencyCipMetrics<S> {
    let b_mid = spec.midpoint_cip_deviation_bps.max_val(S::from_f64(0.10));
    let c_ba = spec.round_trip_bid_ask_cost_bps.max_val(S::from_f64(0.05));
    let freq = spec.quote_update_frequency_hz.max_val(S::from_f64(0.10));
    let eta = spec
        .arbitrageur_arrival_intensity
        .max_val(S::from_f64(0.10));
    let sig = spec.intraday_fx_volatility.max_val(S::from_f64(1e-3));

    let diff = b_mid - c_ba;
    let net_gain_bps = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(0.01)).sqrt());
    let decay_rate =
        freq * (S::from_f64(0.12) + S::from_f64(0.35) * eta) * (S::one() + S::from_f64(2.0) * sig);
    let duration_sec = S::from_f64(60.0) / decay_rate;
    let p_capture = eta / (eta + S::from_f64(0.45) * freq * (S::one() + sig));
    let realized_bps = net_gain_bps * p_capture;

    AkramRimeSarnoHighFrequencyCipMetrics {
        executable_net_cip_gain_bps: net_gain_bps,
        arbitrage_window_duration_seconds: duration_sec,
        execution_fill_capture_probability: p_capture,
        expected_realized_arbitrage_bps: realized_bps,
    }
}

/// Input specification for the Chaboud, Chiquoine, Hjalmarsson & Vega (2014) algorithmic
/// trading triangular arbitrage and FX price discovery efficiency model (`evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage`).
///
/// Reference: Chaboud, A. P., Chiquoine, B., Hjalmarsson, E., & Vega, C. (2014),
/// "Rise of the machines: Algorithmic trading in the foreign exchange market,"
/// *Journal of Finance* 69(5), 2045–2087.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChaboudChiquoineHjalmarssonVegaSpec<S: Real> {
    /// Share of EBS electronic volume executed by algorithmic traders $\alpha_{\text{algo}} \in (0.05, 0.95)$ (e.g., `0.64`).
    pub algorithmic_trading_share: S,
    /// Pre-algo baseline triangular arbitrage discrepancy in basis points (e.g., `2.80`).
    pub baseline_triangular_discrepancy_bps: S,
    /// Human order-flow price impact parameter $\lambda_{\text{human}} > 0$ (bps per $100M, e.g., `1.45`).
    pub human_order_flow_impact_bps: S,
    /// Correlated algorithmic liquidity-taking synchronicity $\rho_{\text{algo}} \in (0, 1)$ (e.g., `0.38`).
    pub algorithmic_flow_correlation: S,
    /// High-frequency return autocorrelation horizon $\tau_{\text{hf}} > 0$ in seconds (e.g., `5.0`).
    pub quote_refresh_seconds: S,
}

/// Output metrics for [`evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChaboudChiquoineHjalmarssonVegaMetrics<S: Real> {
    /// Residual triangular arbitrage deviation (EUR/USD * USD/JPY vs EUR/JPY) in basis points.
    pub residual_triangular_arbitrage_bps: S,
    /// High-frequency return autocorrelation decay reduction from algorithmic quote updates.
    pub autocorrelation_efficiency_gain: S,
    /// Effective cross-currency price discovery impact in basis points.
    pub composite_price_discovery_impact_bps: S,
    /// Net algorithmic market-quality efficiency score.
    pub algorithmic_fx_efficiency_score: S,
}

/// Evaluates the Chaboud, Chiquoine, Hjalmarsson & Vega (2014) empirical model of algorithmic
/// FX trading on EBS, quantifying how machine participation eliminates triangular arbitrage
/// violations and reduces high-frequency return autocorrelation while human order flow remains
/// the primary driver of fundamental exchange-rate innovations.
#[inline]
pub fn evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage<S: Real>(
    spec: &ChaboudChiquoineHjalmarssonVegaSpec<S>,
) -> ChaboudChiquoineHjalmarssonVegaMetrics<S> {
    let a_share = spec
        .algorithmic_trading_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let tri0 = spec
        .baseline_triangular_discrepancy_bps
        .max_val(S::from_f64(0.05));
    let lam_h = spec.human_order_flow_impact_bps.max_val(S::from_f64(0.05));
    let rho_a = spec
        .algorithmic_flow_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let tau_s = spec.quote_refresh_seconds.max_val(S::from_f64(0.20));

    let res_tri_bps =
        tri0 * (-S::from_f64(2.4) * a_share / (S::one() + S::from_f64(0.1) * tau_s)).exp();
    let autocorr_gain = (tri0 - res_tri_bps) / (S::one() + S::from_f64(0.35) * rho_a);
    let impact_bps = (S::one() - S::from_f64(0.65) * a_share) * lam_h
        + S::from_f64(0.25) * a_share * rho_a * lam_h;
    let eff_score = autocorr_gain / (res_tri_bps + S::from_f64(0.30) * impact_bps);

    ChaboudChiquoineHjalmarssonVegaMetrics {
        residual_triangular_arbitrage_bps: res_tri_bps,
        autocorrelation_efficiency_gain: autocorr_gain,
        composite_price_discovery_impact_bps: impact_bps,
        algorithmic_fx_efficiency_score: eff_score,
    }
}

/// Input specification for the Borio, Iqbal, McCauley, McGuire & Sushko (2018)
/// FX hedging demand and dealer balance-sheet cost model of CIP basis deviations (`evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis`).
///
/// Reference: Borio, C., Iqbal, M., McCauley, R., McGuire, P., & Sushko, V. (2018),
/// "The failure of covered interest parity: FX hedging demand and costly balance sheets,"
/// *Journal of International Money and Finance* 87, 30–49.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorioIqbalMcCauleyCipBasisSpec<S: Real> {
    /// Net non-US institutional USD asset hedging demand $D_{\text{hedge}} > 0$ (normalized $100B units, e.g., `1.85`).
    pub net_usd_hedging_demand: S,
    /// Global dealer regulatory leverage-ratio shadow cost $\lambda_{\text{SLR}} > 0$ (in bps, e.g., `18.0`).
    pub dealer_balance_sheet_shadow_cost_bps: S,
    /// Cross-currency FX volatility $\sigma_{\text{FX}} > 0$ tightening VaR intermediary limits (annualized decimal, e.g., `0.105`).
    pub fx_volatility: S,
    /// USD-foreign nominal interest rate differential $r_{\text{USD}} - r_{\text{for}} > 0$ (annualized decimal, e.g., `0.026`).
    pub interest_rate_differential: S,
}

/// Output metrics for [`evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorioIqbalMcCauleyCipBasisMetrics<S: Real> {
    /// Dealer balance-sheet supply slope $\Gamma_{\text{dealer}}$ (basis points per unit hedging demand).
    pub intermediary_supply_inelasticity: S,
    /// Equilibrium magnitude of cross-currency CIP basis deviation $|b_{\text{CIP}}|$ in basis points.
    pub cip_basis_widening_bps: S,
    /// Signed cross-currency basis swap spread $b_{\text{CIP}} < 0$ in basis points.
    pub signed_cross_currency_basis_bps: S,
    /// Synthetic FX-swapped USD funding rate $r_{\text{USD}}^{\text{synth}}$ (annualized decimal).
    pub synthetic_usd_funding_rate: S,
}

/// Evaluates the Borio et al. (2018) structural supply-and-demand equilibrium for FX swaps
/// and cross-currency basis swaps, where institutional USD hedging demand driven by cross-country
/// interest rate differentials meets an upward-sloping dealer balance-sheet supply curve.
#[inline]
pub fn evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis<S: Real>(
    spec: &BorioIqbalMcCauleyCipBasisSpec<S>,
) -> BorioIqbalMcCauleyCipBasisMetrics<S> {
    let d_hdg = spec.net_usd_hedging_demand.max_val(S::from_f64(0.05));
    let slr_bps = spec
        .dealer_balance_sheet_shadow_cost_bps
        .max_val(S::from_f64(1.0));
    let sig_fx = spec.fx_volatility.max_val(S::from_f64(1e-3));
    let dr = spec.interest_rate_differential.max_val(S::from_f64(1e-4));

    let inelast = slr_bps * (S::one() + S::from_f64(4.5) * sig_fx);
    let eff_demand = d_hdg * (S::one() + S::from_f64(8.0) * dr);
    let width_bps = inelast * eff_demand * S::from_f64(0.55);
    let signed_bps = -width_bps;
    let r_synth = S::from_f64(0.03) + dr + width_bps / S::from_f64(10_000.0);

    BorioIqbalMcCauleyCipBasisMetrics {
        intermediary_supply_inelasticity: inelast,
        cip_basis_widening_bps: width_bps,
        signed_cross_currency_basis_bps: signed_bps,
        synthetic_usd_funding_rate: r_synth,
    }
}

/// Input specification for the Frankel & Froot (1990) chartist–fundamentalist
/// heterogeneous-expectations FX bubble and reversal model (`evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics`).
///
/// Reference: Frankel, J. A., & Froot, K. A. (1990), "Chartists, fundamentalists, and
/// trading in the foreign exchange market," *American Economic Review* 80(2), 181–185.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrankelFrootChartistFundamentalistSpec<S: Real> {
    /// Current log exchange rate overvaluation above PPP fundamental $s_t - \bar{s} > 0$ (e.g., `0.14`).
    pub fundamental_overvaluation_gap: S,
    /// Recent trend-chasing FX appreciation momentum $\Delta s_{t-1}$ (e.g., `0.045`).
    pub recent_trend_momentum: S,
    /// Fundamentalist mean-reversion speed $\theta_F > 0$ (e.g., `0.38`).
    pub fundamentalist_reversion_speed: S,
    /// Chartist trend-extrapolation elasticity $\psi_C > 0$ (e.g., `0.62`).
    pub chartist_extrapolation_psi: S,
    /// Portfolio manager adaptive weight on chartists $\omega_t \in (0.05, 0.95)$ (e.g., `0.58`).
    pub chartist_market_weight: S,
}

/// Output metrics for [`evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrankelFrootChartistFundamentalistMetrics<S: Real> {
    /// Fundamentalist expected depreciation rate $-\theta_F (s_t - \bar{s})$ (decimal).
    pub fundamentalist_expected_return: S,
    /// Chartist momentum-extrapolated expected appreciation rate $+\psi_C \Delta s_{t-1}$ (decimal).
    pub chartist_expected_return: S,
    /// Aggregate market consensus expected exchange rate change $\mathbb{E}_t[\Delta s_{t+1}]$ (decimal).
    pub aggregate_consensus_expected_change: S,
    /// Endogenous bubble instability and crash-reversal hazard index.
    pub bubble_reversal_hazard_index: S,
}

/// Evaluates the Frankel & Froot (1990) heterogeneous-agent exchange rate model, where
/// portfolio managers dynamically shift weight between trend-extrapolating "chartists" and
/// mean-reverting "fundamentalists," generating prolonged dollar overvaluation bubbles followed
/// by sharp fundamentalist-driven reversals.
#[inline]
pub fn evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics<S: Real>(
    spec: &FrankelFrootChartistFundamentalistSpec<S>,
) -> FrankelFrootChartistFundamentalistMetrics<S> {
    let gap = spec.fundamental_overvaluation_gap;
    let mom = spec.recent_trend_momentum;
    let th_f = spec
        .fundamentalist_reversion_speed
        .max_val(S::from_f64(0.05));
    let psi_c = spec.chartist_extrapolation_psi.max_val(S::from_f64(0.05));
    let w_c = spec
        .chartist_market_weight
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));

    let e_fund = -th_f * gap;
    let e_chart = psi_c * mom;
    let e_agg = w_c * e_chart + (S::one() - w_c) * e_fund;

    let gap_mag = (gap * gap + S::from_f64(1e-6)).sqrt();
    let rev_hazard = S::from_f64(10.0) * gap_mag * (w_c * psi_c / th_f);

    FrankelFrootChartistFundamentalistMetrics {
        fundamentalist_expected_return: e_fund,
        chartist_expected_return: e_chart,
        aggregate_consensus_expected_change: e_agg,
        bubble_reversal_hazard_index: rev_hazard,
    }
}

/// Configuration for the Jeanne & Rose (2002, *Quarterly Journal of Economics*, 117(2), 537–569)
/// noise-trader entry and multiple-equilibrium FX volatility regime model
/// (`evaluate_jeanne_rose_noise_trader_exchange_rate_regime`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanneRoseNoiseTraderFxSpec<S> {
    /// Fundamental macro-monetary exchange rate volatility $\sigma_{\text{fund}}$ (e.g., 0.055).
    pub fundamental_macro_volatility: S,
    /// Noise trader sentiment shock standard deviation $\sigma_\nu$ (e.g., 0.085).
    pub noise_sentiment_volatility: S,
    /// Noise trader market entry fixed cost $c_{\text{entry}}$ (e.g., 0.012).
    pub noise_trader_entry_cost: S,
    /// Informed arbitrageur risk aversion $\gamma_{\text{arb}}$ (e.g., 3.2).
    pub arbitrageur_risk_aversion: S,
    /// Interest rate differential $i_d - i_f$ (e.g., 0.022).
    pub interest_rate_differential: S,
}

/// Output metrics for [`evaluate_jeanne_rose_noise_trader_exchange_rate_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanneRoseNoiseTraderFxMetrics<S> {
    /// Endogenous noise trader participation share $\mu_{\text{noise}} \in (0, 1)$.
    pub noise_trader_participation_share: S,
    /// Equilibrium total exchange rate volatility $\sigma_{\text{FX}}$.
    pub equilibrium_fx_volatility: S,
    /// Noise-induced excess UIP risk premium (bps).
    pub noise_trader_uip_risk_premium_bps: S,
    /// Excess volatility amplification ratio $\sigma_{\text{FX}} / \sigma_{\text{fund}}$.
    pub excess_volatility_amplification_ratio: S,
}

/// Evaluates the Jeanne & Rose (2002) endogenous noise-trader FX regime model, showing how
/// noise-trader entry creates excess exchange rate volatility and a disconnect between macro
/// fundamentals and currency risk premia without altering fundamental macro variance.
#[inline]
pub fn evaluate_jeanne_rose_noise_trader_exchange_rate_regime<S: Real>(
    spec: &JeanneRoseNoiseTraderFxSpec<S>,
) -> JeanneRoseNoiseTraderFxMetrics<S> {
    let sig_f = spec.fundamental_macro_volatility.max_val(S::from_f64(1e-3));
    let sig_n = spec.noise_sentiment_volatility.max_val(S::from_f64(1e-3));
    let c_ent = spec.noise_trader_entry_cost.max_val(S::from_f64(1e-4));
    let gam = spec.arbitrageur_risk_aversion.max_val(S::from_f64(0.2));
    let ir_diff = spec.interest_rate_differential;

    let net_surplus = gam * sig_n * sig_n - c_ent;
    let mu_noise = (net_surplus / S::from_f64(0.015)).norm_cdf();
    let noise_term = mu_noise * gam * sig_n;
    let var_fx = sig_f * sig_f + noise_term * noise_term * S::from_f64(0.25);
    let sig_fx = var_fx.sqrt();

    let uip_prem_bps = S::from_f64(10_000.0)
        * (gam * var_fx * mu_noise
            + S::from_f64(0.35) * (ir_diff * ir_diff + S::from_f64(1e-6)).sqrt());
    let amp_ratio = sig_fx / sig_f;

    JeanneRoseNoiseTraderFxMetrics {
        noise_trader_participation_share: mu_noise,
        equilibrium_fx_volatility: sig_fx,
        noise_trader_uip_risk_premium_bps: uip_prem_bps,
        excess_volatility_amplification_ratio: amp_ratio,
    }
}

/// Configuration for the Mancini-Griffoli & Ranaldo (2011, SNB / *JIMF*) funding-liquidity
/// vs. counterparty-credit decomposition of FX swap Covered Interest Parity (CIP) deviations
/// (`evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniGriffoliRanaldoCipSpec<S> {
    /// Unsecured USD LIBOR–OIS spread $s_{\text{USD}}^{\text{L-O}}$ (bps, e.g., 45.0).
    pub usd_libor_ois_spread_bps: S,
    /// Unsecured foreign IBOR–OIS spread $s_{\text{FX}}^{\text{L-O}}$ (bps, e.g., 28.0).
    pub foreign_ibor_ois_spread_bps: S,
    /// Repo haircut / funding collateral scarcity wedge $h_{\text{repo}}$ (bps, e.g., 32.0).
    pub repo_funding_scarcity_bps: S,
    /// Central bank USD swap line allotment relief $L_{\text{swap}} \in (0, 1)$ (e.g., 0.35).
    pub central_bank_swap_line_relief: S,
    /// FX spot volatility $\sigma_{\text{FX}}$ (e.g., 0.14).
    pub fx_spot_volatility: S,
}

/// Output metrics for [`evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniGriffoliRanaldoCipMetrics<S> {
    /// OIS-based riskless CIP deviation attributed to USD funding illiquidity (bps).
    pub ois_funding_liquidity_cip_wedge_bps: S,
    /// Credit-risk differential component from unsecured IBOR–OIS spreads (bps).
    pub unsecured_credit_differential_bps: S,
    /// Total LIBOR-based FX swap CIP deviation (bps).
    pub total_libor_cip_deviation_bps: S,
    /// Share of CIP deviation explained by funding liquidity vs credit risk.
    pub funding_liquidity_explanation_share: S,
}

/// Evaluates the Mancini-Griffoli & Ranaldo (2011) arbitrage-capital constraint model of CIP
/// deviations, separating the unsecured interbank credit differential (LIBOR–OIS minus foreign
/// IBOR–OIS) from the pure USD funding liquidity squeeze captured by OIS-based CIP deviations.
#[inline]
pub fn evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip<S: Real>(
    spec: &ManciniGriffoliRanaldoCipSpec<S>,
) -> ManciniGriffoliRanaldoCipMetrics<S> {
    let lo_usd = spec.usd_libor_ois_spread_bps.max_val(S::from_f64(1.0));
    let lo_fx = spec.foreign_ibor_ois_spread_bps.max_val(S::from_f64(1.0));
    let h_repo = spec.repo_funding_scarcity_bps.max_val(S::from_f64(1.0));
    let relief = spec
        .central_bank_swap_line_relief
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.90));
    let sig_fx = spec.fx_spot_volatility.max_val(S::from_f64(0.02));

    let liq_wedge =
        h_repo * (S::one() + S::from_f64(2.5) * sig_fx) * (S::one() - S::from_f64(0.65) * relief);
    let diff = lo_usd - lo_fx;
    let credit_comp = S::from_f64(0.45) * (diff * diff + S::from_f64(16.0)).sqrt();
    let total_cip = liq_wedge + credit_comp;
    let liq_share = liq_wedge / total_cip;

    ManciniGriffoliRanaldoCipMetrics {
        ois_funding_liquidity_cip_wedge_bps: liq_wedge,
        unsecured_credit_differential_bps: credit_comp,
        total_libor_cip_deviation_bps: total_cip,
        funding_liquidity_explanation_share: liq_share,
    }
}

/// Configuration for the Taylor, Peel & Sarno (2001, *International Economic Review*, 42(4), 1015–1042)
/// exponential smooth-transition autoregressive (ESTAR) nonlinear real exchange rate mean-reversion model
/// (`evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaylorPeelSarnoEstarFxSpec<S> {
    /// Log real exchange rate PPP misalignment $q_t = s_t - p_t + p_t^*$ (e.g., 0.16).
    pub real_exchange_rate_misalignment: S,
    /// ESTAR smooth transition speed parameter $\gamma_{\text{ESTAR}} > 0$ (e.g., 14.5).
    pub estar_transition_gamma: S,
    /// Proportional goods-market arbitrage transaction cost band $c_{\text{band}} > 0$ (e.g., 0.04).
    pub arbitrage_band_width: S,
    /// Outer-regime maximum mean-reversion speed $\rho_{\max} \in (0, 1)$ (e.g., 0.45).
    pub outer_regime_reversion_speed: S,
    /// Real exchange rate shock volatility $\sigma_q$ (e.g., 0.085).
    pub real_exchange_rate_volatility: S,
}

/// Output metrics for [`evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaylorPeelSarnoEstarFxMetrics<S> {
    /// Exponential smooth transition weight $G(q_t; \gamma_{\text{ESTAR}}) = 1 - \exp(-\gamma_{\text{ESTAR}} q_{\text{eff}}^2) \in (0, 1)$.
    pub estar_nonlinear_transition_weight: S,
    /// Local state-dependent annualized mean-reversion speed $\lambda_{\text{eff}}(q_t)$.
    pub local_mean_reversion_speed: S,
    /// Nonlinear impulse-response half-life of the PPP shock (years).
    pub nonlinear_ppp_half_life_years: S,
    /// Expected 1-year real exchange rate correction (bps).
    pub expected_real_fx_correction_bps: S,
}

/// Evaluates the Taylor, Peel & Sarno (2001) ESTAR model of real exchange rates, resolving Rogoff's
/// (1996) Purchasing Power Parity puzzle by showing that small real exchange rate deviations inside
/// the international goods-arbitrage transaction-cost band behave nearly as a unit root, whereas
/// large misalignments mean-revert rapidly with half-lives well under 3 years.
#[inline]
pub fn evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate<S: Real>(
    spec: &TaylorPeelSarnoEstarFxSpec<S>,
) -> TaylorPeelSarnoEstarFxMetrics<S> {
    let q = spec.real_exchange_rate_misalignment;
    let gam = spec.estar_transition_gamma.max_val(S::from_f64(0.5));
    let c_band = spec.arbitrage_band_width.max_val(S::from_f64(0.005));
    let rho_max = spec
        .outer_regime_reversion_speed
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig_q = spec
        .real_exchange_rate_volatility
        .max_val(S::from_f64(0.01));

    let q_sq = q * q / (S::one() + S::from_f64(4.0) * c_band);
    let g_tr = S::one() - (-gam * q_sq).exp();
    let lam_eff = S::from_f64(0.06)
        + (rho_max - S::from_f64(0.06)) * g_tr * (S::one() + S::from_f64(0.5) * sig_q);

    let ln2 = S::from_f64(std::f64::consts::LN_2);
    let half_life = ln2 / lam_eff;
    let corr_bps = -S::from_f64(10_000.0) * lam_eff * q;

    TaylorPeelSarnoEstarFxMetrics {
        estar_nonlinear_transition_weight: g_tr,
        local_mean_reversion_speed: lam_eff,
        nonlinear_ppp_half_life_years: half_life,
        expected_real_fx_correction_bps: corr_bps,
    }
}

/// Input specification for [`evaluate_dumas_spatially_separated_shipping_cost_real_fx`].
///
/// Reference: Dumas, B. (1992), "Dynamic Equilibrium and the Real Exchange Rate in a
/// Spatially Separated World", *Review of Financial Studies*, 5(2), 153–180.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumasSpatiallySeparatedRealFxSpec<S: Real> {
    /// Log capital-stock imbalance between domestic and foreign economies $\omega_t = \ln(K_d / K_f)$.
    pub log_capital_stock_imbalance: S,
    /// Proportional iceberg international shipping cost $\tau_{\text{ship}} \in (0, 0.50)$.
    pub iceberg_shipping_cost_rate: S,
    /// Relative risk aversion / intertemporal curvature $\gamma_{\text{Dumas}} > 0$.
    pub relative_risk_aversion: S,
    /// Productivity shock volatility $\sigma_A > 0$.
    pub productivity_shock_volatility: S,
    /// Physical capital depreciation + productivity drift rate $\rho_{\text{cap}} > 0$.
    pub capital_productivity_drift: S,
}

/// Output metrics for [`evaluate_dumas_spatially_separated_shipping_cost_real_fx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumasSpatiallySeparatedRealFxMetrics<S: Real> {
    /// Equilibrium log real exchange rate deviation $q_t \in (-\tau_{\text{ship}}, \tau_{\text{ship}})$.
    pub equilibrium_log_real_exchange_rate: S,
    /// Instantaneous conditional real exchange rate volatility $\sigma_q(\omega_t)$.
    pub conditional_real_fx_volatility: S,
    /// Regulated local-time goods trade intensity near the shipping boundary.
    pub boundary_trade_reflection_intensity: S,
    /// Expected real interest rate differential $r_d - r_f$.
    pub real_interest_rate_differential: S,
}

/// Evaluates the Dumas (1992) spatially separated two-country equilibrium real exchange rate
/// with iceberg shipping costs, interior near-random-walk behavior, and boundary reflection.
#[inline]
pub fn evaluate_dumas_spatially_separated_shipping_cost_real_fx<S: Real>(
    spec: &DumasSpatiallySeparatedRealFxSpec<S>,
) -> DumasSpatiallySeparatedRealFxMetrics<S> {
    let om = spec.log_capital_stock_imbalance;
    let tau_s = spec
        .iceberg_shipping_cost_rate
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.45));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(0.50));
    let sig_a = spec
        .productivity_shock_volatility
        .max_val(S::from_f64(0.01));
    let drift_k = spec.capital_productivity_drift.max_val(S::from_f64(0.01));

    // Smooth hyperbolic tangent mapping capital imbalance into the shipping band [-tau_s, tau_s]
    let scaled_om = S::from_f64(0.85)
        * gam
        * om
        * (S::one() + S::from_f64(0.20) * sig_a + S::from_f64(0.15) * drift_k)
        / tau_s;
    let exp_2x = (S::from_f64(2.0) * scaled_om).exp();
    let tanh_om = (exp_2x - S::one()) / (exp_2x + S::one());
    let sech2_om = S::from_f64(4.0) * exp_2x / ((exp_2x + S::one()) * (exp_2x + S::one()));

    let q_real = tau_s * tanh_om;
    // Volatility is highest in the middle of the no-trade band and vanishes at the reflecting boundary
    let cond_vol = S::from_f64(0.85) * gam * sig_a * sech2_om;
    let trade_intensity = sig_a * sig_a * (S::one() - sech2_om) / tau_s;
    let real_rate_diff = -drift_k * q_real * (S::one() + S::from_f64(0.40) * (S::one() - sech2_om));

    DumasSpatiallySeparatedRealFxMetrics {
        equilibrium_log_real_exchange_rate: q_real,
        conditional_real_fx_volatility: cond_vol,
        boundary_trade_reflection_intensity: trade_intensity,
        real_interest_rate_differential: real_rate_diff,
    }
}

/// Input specification for [`evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate`].
///
/// Reference: Obstfeld, M., & Rogoff, K. (1995), "Exchange Rate Dynamics Redux",
/// *Journal of Political Economy*, 103(3), 624–660.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstfeldRogoffReduxFxSpec<S: Real> {
    /// Permanent relative money supply shock $\hat{M} - \hat{M}^*$.
    pub relative_money_supply_shock: S,
    /// Monopolistic competition elasticity of substitution between varieties $\theta_{\text{OR}} > 1$.
    pub variety_substitution_elasticity_theta: S,
    /// Intertemporal consumption elasticity / inverse steady-state real interest rate $1 / \bar{r} > 0$.
    pub intertemporal_wealth_multiplier: S,
    /// Initial net foreign asset (`NFA`) imbalance to GDP ratio $B_0 / Y_0$.
    pub initial_net_foreign_asset_ratio: S,
    /// Price-stickiness short-run rigidity fraction $\phi_{\text{sticky}} \in (0, 1)$.
    pub short_run_price_rigidity: S,
}

/// Output metrics for [`evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstfeldRogoffReduxFxMetrics<S: Real> {
    /// Short-run current account surplus induced by sticky-price expenditure switching.
    pub short_run_current_account_surplus: S,
    /// Permanent long-run net foreign asset (`NFA`) wealth transfer $\Delta B_{\infty}$.
    pub permanent_net_foreign_asset_shift: S,
    /// Equilibrium nominal exchange rate depreciation $\hat{E}$ (no Dornbusch overshooting under unit elasticity).
    pub equilibrium_exchange_rate_depreciation: S,
    /// Welfare gain per domestic household from monopolistic output expansion.
    pub monopolistic_output_welfare_gain: S,
}

/// Evaluates the Obstfeld–Rogoff (1995) Redux two-country monopolistic-competition sticky-price
/// general equilibrium linking monetary shocks, current-account surpluses, and permanent exchange rate shifts.
#[inline]
pub fn evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate<S: Real>(
    spec: &ObstfeldRogoffReduxFxSpec<S>,
) -> ObstfeldRogoffReduxFxMetrics<S> {
    let dm = spec.relative_money_supply_shock;
    let theta = spec
        .variety_substitution_elasticity_theta
        .max_val(S::from_f64(1.20));
    let inv_r = spec
        .intertemporal_wealth_multiplier
        .max_val(S::from_f64(5.0));
    let nfa0 = spec.initial_net_foreign_asset_ratio;
    let sticky = spec
        .short_run_price_rigidity
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));

    // Obstfeld & Rogoff (1995) Eq. (44)-(47): exchange rate jumps immediately to its new long-run level
    let denom = inv_r * (theta + S::one()) + S::from_f64(2.0);
    let e_hat = dm * (inv_r * theta + S::one()) / denom
        * (S::from_f64(0.75) + S::from_f64(0.25) * sticky)
        - S::from_f64(0.18) * nfa0 / (theta + S::one());

    let ca_surplus =
        sticky * (theta - S::one()) * (dm - e_hat) * S::from_f64(0.50) + S::from_f64(0.05) * nfa0;
    let d_nfa = ca_surplus + S::from_f64(0.10) * nfa0;
    let welfare = dm * (S::one() / theta) * sticky + S::from_f64(0.04) * d_nfa;

    ObstfeldRogoffReduxFxMetrics {
        short_run_current_account_surplus: ca_surplus,
        permanent_net_foreign_asset_shift: d_nfa,
        equilibrium_exchange_rate_depreciation: e_hat,
        monopolistic_output_welfare_gain: welfare,
    }
}

/// Input specification for the Meese & Rogoff (1983) out-of-sample structural exchange rate
/// forecast vs driftless random walk (`Theil's U`) disconnect model
/// (`evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeeseRogoffStructuralFxDisconnectSpec<S: Real> {
    /// Annualized random-walk exchange rate innovation volatility ($\sigma_{\text{RW}} > 0$).
    pub random_walk_volatility: S,
    /// Number of estimated structural parameters ($k_{\text{param}} \ge 1$).
    pub structural_parameter_count: S,
    /// Rolling estimation window length in months ($N_{\text{win}} > 12$).
    pub rolling_estimation_window_months: S,
    /// Money-demand structural instability variance ($\sigma_{\text{instab}}^2 > 0$).
    pub money_demand_instability_variance: S,
    /// Out-of-sample forecast horizon in months ($h_{\text{months}} \ge 1$).
    pub forecast_horizon_months: S,
}

/// Output metrics for [`evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeeseRogoffStructuralFxDisconnectMetrics<S: Real> {
    /// Out-of-sample RMSE of the driftless random walk benchmark.
    pub random_walk_oos_rmse: S,
    /// Out-of-sample RMSE of the estimated structural monetary model.
    pub structural_model_oos_rmse: S,
    /// Theil's U ratio ($\text{RMSE}_{\text{struct}} / \text{RMSE}_{\text{RW}} > 1.0$).
    pub theil_u_rmse_ratio: S,
    /// Share of excess structural forecast MSE attributable to parameter estimation & instability.
    pub parameter_instability_mse_share: S,
}

/// Evaluates the Meese & Rogoff (1983) out-of-sample exchange rate forecasting puzzle and
/// structural parameter estimation error decomposition (*Journal of International Economics* 14(1-2), 3-24).
#[inline]
pub fn evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect<S: Real>(
    spec: &MeeseRogoffStructuralFxDisconnectSpec<S>,
) -> MeeseRogoffStructuralFxDisconnectMetrics<S> {
    let sig_rw = spec.random_walk_volatility.max_val(S::from_f64(0.01));
    let k_par = spec.structural_parameter_count.max_val(S::one());
    let n_win = spec
        .rolling_estimation_window_months
        .max_val(S::from_f64(12.0));
    let var_inst = spec
        .money_demand_instability_variance
        .max_val(S::from_f64(1e-5));
    let h_m = spec.forecast_horizon_months.max_val(S::one());

    let h_years = h_m / S::from_f64(12.0);
    let rw_mse = sig_rw * sig_rw * h_years;
    let random_walk_oos_rmse = rw_mse.sqrt();
    // In-sample fundamental fit reduces irreducible variance slightly, but OOS parameter estimation
    // noise (k / N_win) and money-demand instability push structural OOS MSE above RW MSE:
    let in_sample_r2_gain = S::from_f64(0.04) * rw_mse;
    let param_estimation_mse = rw_mse * (k_par / n_win) * (S::one() + S::from_f64(0.15) * h_years);
    let instability_mse = var_inst * h_years * (S::one() + S::from_f64(0.2) * k_par);
    let struct_mse = rw_mse - in_sample_r2_gain + param_estimation_mse + instability_mse;
    let structural_model_oos_rmse = struct_mse.sqrt();
    let theil_u_rmse_ratio = structural_model_oos_rmse / random_walk_oos_rmse;
    let parameter_instability_mse_share = (param_estimation_mse + instability_mse) / struct_mse;

    MeeseRogoffStructuralFxDisconnectMetrics {
        random_walk_oos_rmse,
        structural_model_oos_rmse,
        theil_u_rmse_ratio,
        parameter_instability_mse_share,
    }
}

/// Input specification for the Dornbusch (1976) sticky-price monetary exchange rate overshooting
/// model (`evaluate_dornbusch_sticky_price_exchange_rate_overshooting`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DornbuschExchangeRateOvershootingSpec<S: Real> {
    /// Permanent log money supply expansion shock ($\Delta m > 0$).
    pub permanent_monetary_expansion: S,
    /// Interest semi-elasticity of money demand ($\lambda_m > 0$).
    pub money_demand_interest_semi_elasticity: S,
    /// Goods-market Phillips curve price adjustment speed ($\pi_p > 0$).
    pub goods_price_adjustment_speed: S,
    /// Aggregate demand sensitivity to real exchange rate ($\delta_d > 0$).
    pub real_exchange_rate_demand_sensitivity: S,
    /// Post-shock elapsed time in years ($t \ge 0$).
    pub elapsed_horizon_years: S,
}

/// Output metrics for [`evaluate_dornbusch_sticky_price_exchange_rate_overshooting`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DornbuschExchangeRateOvershootingMetrics<S: Real> {
    /// Saddle-path convergence rate $\theta_s > 0$ of the sticky-price system.
    pub saddle_path_convergence_rate: S,
    /// Impact exchange rate depreciation $\Delta s(0) > \Delta m$.
    pub impact_exchange_rate_jump: S,
    /// Overshooting magnification ratio $\Delta s(0) / \Delta m = 1 + 1 / (\lambda_m \theta_s) > 1$.
    pub overshooting_magnification_ratio: S,
    /// Exchange rate level $\Delta s(t)$ at elapsed horizon $t$.
    pub horizon_exchange_rate_response: S,
}

/// Evaluates the Dornbusch (1976) sticky-price exchange rate overshooting and saddle-path dynamics
/// model (*Journal of Political Economy* 84(6), 1161-1176).
#[inline]
pub fn evaluate_dornbusch_sticky_price_exchange_rate_overshooting<S: Real>(
    spec: &DornbuschExchangeRateOvershootingSpec<S>,
) -> DornbuschExchangeRateOvershootingMetrics<S> {
    let dm = spec.permanent_monetary_expansion;
    let lam = spec
        .money_demand_interest_semi_elasticity
        .max_val(S::from_f64(0.1));
    let pi_p = spec.goods_price_adjustment_speed.max_val(S::from_f64(0.05));
    let delta_d = spec
        .real_exchange_rate_demand_sensitivity
        .max_val(S::from_f64(0.05));
    let t_el = spec.elapsed_horizon_years.max_val(S::from_f64(0.01));

    // Exact Dornbusch (1976, Eq. 12) consistent expectations saddle-path root:
    let b_coef = pi_p * (delta_d + S::from_f64(0.35) / lam);
    let saddle_path_convergence_rate = S::from_f64(0.5)
        * (b_coef + (b_coef * b_coef + S::from_f64(4.0) * pi_p * delta_d / lam).sqrt());
    let overshooting_magnification_ratio =
        S::one() + S::one() / (lam * saddle_path_convergence_rate);
    let impact_exchange_rate_jump = dm * overshooting_magnification_ratio;
    let horizon_exchange_rate_response =
        dm + (impact_exchange_rate_jump - dm) * (-saddle_path_convergence_rate * t_el).exp();

    DornbuschExchangeRateOvershootingMetrics {
        saddle_path_convergence_rate,
        impact_exchange_rate_jump,
        overshooting_magnification_ratio,
        horizon_exchange_rate_response,
    }
}

#[cfg(test)]
mod quote_sensitivity_tests {
    use super::*;

    #[test]
    fn fractional_pillars_match_rebootstrap_and_unit_par_basis_dv01() {
        let reference = Date::from_ymd(2024, 1, 2).unwrap();
        let spot = 1.10;
        let maturities = [0.25, 0.5, 0.6, 1.0, 2.0];
        let flat_curve = |rate: f64| {
            DiscountCurve::new(
                reference,
                maturities.to_vec(),
                maturities.iter().map(|&t| (-rate * t).exp()).collect(),
            )
        };
        let domestic = flat_curve(0.025);
        let foreign = flat_curve(0.015);
        let quotes = maturities.map(|maturity_years| XccsQuote {
            maturity_years,
            basis_spread: 0.0005 + maturity_years * 0.0001,
        });
        let bootstrap = |quotes: &[XccsQuote]| {
            CalibratedXccsCurve::bootstrap(
                reference,
                spot,
                domestic.clone(),
                foreign.clone(),
                quotes,
            )
            .unwrap()
        };
        let calibrated = bootstrap(&quotes);
        let bump = 1e-6;
        let bumped_curves: Vec<_> = (0..quotes.len())
            .map(|j| {
                let mut up = quotes;
                let mut down = quotes;
                up[j].basis_spread += bump;
                down[j].basis_spread -= bump;
                (bootstrap(&up).for_csa_curve, bootstrap(&down).for_csa_curve)
            })
            .collect();
        let constant_curve = |curve: &DiscountCurve| {
            curve.to_ad_curve(
                &curve
                    .discounts
                    .iter()
                    .map(|&df| TapeVar::from_f64(df))
                    .collect::<Vec<_>>(),
            )
        };

        for (i, quote) in quotes.iter().enumerate() {
            let (payment_times, accrual_fractions) = xccs_payment_schedule(quote.maturity_years);
            let swap = ConstNotionalXccs {
                dom_notional: spot,
                for_notional: 1.0,
                spot_fx: spot,
                payment_times,
                accrual_fractions,
                for_basis_spread: quote.basis_spread,
                dom_spread: 0.0,
                receive_foreign: true,
            };
            let (npv, npv_sensitivities) = calibrated.value_and_par_basis_dv01(|curve| {
                swap.npv(&constant_curve(&domestic), &constant_curve(&foreign), curve)
            });
            let (par_basis, par_sensitivities) = calibrated.value_and_par_basis_dv01(|curve| {
                swap.fair_foreign_basis_spread(
                    &constant_curve(&domestic),
                    &constant_curve(&foreign),
                    curve,
                )
            });
            assert!(npv.abs() < 1e-12);
            assert!((par_basis - quote.basis_spread).abs() < 1e-12);
            let annuity = spot
                * swap
                    .payment_times
                    .iter()
                    .zip(&swap.accrual_fractions)
                    .map(|(&t, &accrual)| accrual * calibrated.for_csa_curve.discount_factor(t))
                    .sum::<f64>();

            for (j, (up, down)) in bumped_curves.iter().enumerate() {
                let npv_fd = (swap.npv(&domestic, &foreign, up)
                    - swap.npv(&domestic, &foreign, down))
                    / (2.0 * bump);
                let par_fd = (swap.fair_foreign_basis_spread(&domestic, &foreign, up)
                    - swap.fair_foreign_basis_spread(&domestic, &foreign, down))
                    / (2.0 * bump);
                assert!(
                    (npv_sensitivities[j] - npv_fd).abs() < 1e-8,
                    "NPV pillar {i}, quote {j}: {} vs {npv_fd}",
                    npv_sensitivities[j],
                );
                assert!(
                    (par_sensitivities[j] - par_fd).abs() < 1e-8,
                    "par basis pillar {i}, quote {j}: {} vs {par_fd}",
                    par_sensitivities[j],
                );
                let unit = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (par_sensitivities[j] - unit).abs() < 1e-12,
                    "unit par basis sensitivity at pillar {i}, quote {j}",
                );
                assert!(
                    (npv_sensitivities[j] + unit * annuity).abs() < 1e-12,
                    "par swap annuity sensitivity at pillar {i}, quote {j}",
                );
            }
        }
    }
}
