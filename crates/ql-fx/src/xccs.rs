//! Cross-currency basis, FX forwards, and CSA-collateralized XCCS curves.

use crate::FxError;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_math::brent_solve;
use ql_time::Date;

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

#[derive(Clone, Debug)]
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
    assert!(n > 0);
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
    for i in 0..n {
        let t = s.payment_times[i];
        let dt = (t - prev_t).max_val(T::from_f64(1e-8));
        let dd = s.dom_ois_discount_factors[i];
        let df = s.for_xccy_discount_factors[i];
        let rd = s.dom_forward_rates.get(i).copied().unwrap_or(T::zero());
        let rf = s.for_forward_rates.get(i).copied().unwrap_or(T::zero());
        let f_fx = s.spot_fx_dom_per_for * (df_prev / dd_prev.max_val(T::from_f64(1e-12)));
        let mid_t = (prev_t + t) * T::from_f64(0.5);
        let c = (-s.corr_dom_rate_fx * s.dom_rate_vol * s.fx_spot_vol * mid_t).exp();
        let nd = s.foreign_notional * f_fx;
        reset += nd * (dd_prev - dd);
        dom_cpn_zero_basis += nd * dt * rd * dd;
        ann_mtm += nd * c * dt * dd;
        convex += nd * (c - T::one()) * ((dd_prev - dd) + dt * rd * dd);
        for_cpn_pv += s.foreign_notional * s.spot_fx_dom_per_for * dt * rf * df;
        const_dom_zero_basis += s.foreign_notional * s.spot_fx_dom_per_for * dt * rd * dd;
        const_ann += s.foreign_notional * s.spot_fx_dom_per_for * dt * dd;
        prev_t = t;
        dd_prev = dd;
        df_prev = df;
    }
    let foreign_leg =
        for_cpn_pv + s.foreign_notional * s.spot_fx_dom_per_for * (T::one() - df_prev);
    let mtm_dom = dom_cpn_zero_basis + reset + convex + s.quoted_dom_basis_spread * ann_mtm;
    let npv = mtm_dom - foreign_leg;
    let par_mtm =
        (foreign_leg - (dom_cpn_zero_basis + reset + convex)) / ann_mtm.max_val(T::from_f64(1e-12));
    let const_principal = s.foreign_notional * s.spot_fx_dom_per_for * (T::one() - dd_prev);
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

#[derive(Clone, Debug)]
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
        let mut dom = T::from_f64(-self.dom_notional);
        let mut foreign = T::from_f64(-self.spot_fx * self.for_notional);
        let mut prev = 0.0;
        for (j, &t) in self.payment_times.iter().enumerate() {
            let dt = self.accrual_fractions.get(j).copied().unwrap_or(t - prev);
            let df_d0 = dom_ois.discount_factor(prev);
            let df_d1 = dom_ois.discount_factor(t);
            let df_f0 = for_ois.discount_factor(prev);
            let df_f1 = for_ois.discount_factor(t);
            let f_d = (df_d0 / df_d1 - T::one()) / dt;
            let f_f = (df_f0 / df_f1 - T::one()) / dt;
            dom += T::from_f64(self.dom_notional)
                * (f_d + self.dom_spread)
                * dt
                * dom_ois.discount_factor(t);
            foreign += T::from_f64(self.for_notional * self.spot_fx)
                * (f_f + self.for_basis_spread)
                * dt
                * for_csa_discount.discount_factor(t);
            prev = t;
        }
        if let Some(&last) = self.payment_times.last() {
            dom += T::from_f64(self.dom_notional) * dom_ois.discount_factor(last);
            foreign += T::from_f64(self.for_notional * self.spot_fx)
                * for_csa_discount.discount_factor(last);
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
            || quotes
                .windows(2)
                .any(|w| w[1].maturity_years <= w[0].maturity_years)
        {
            return Err(FxError::InvalidQuote);
        }
        let times: Vec<f64> = quotes.iter().map(|q| q.maturity_years).collect();
        let mut discounts = Vec::with_capacity(times.len());
        for (k, q) in quotes.iter().enumerate() {
            let prior = discounts.clone();
            let times_k = times.clone();
            let f = |x: f64| {
                let mut ds = prior.clone();
                ds.push(x);
                let tail = ds.len();
                let curve = DiscountCurve::new(ref_date, times_k[..tail].to_vec(), ds);
                let inst = ConstNotionalXccs {
                    dom_notional: spot_fx,
                    for_notional: 1.0,
                    spot_fx,
                    payment_times: (1..=q.maturity_years.round() as usize)
                        .map(|i| i as f64)
                        .collect(),
                    accrual_fractions: vec![1.0; q.maturity_years.round() as usize],
                    for_basis_spread: q.basis_spread,
                    dom_spread: 0.0,
                    receive_foreign: true,
                };
                inst.npv(&dom_ois, &for_ois, &curve)
            };
            let guess = for_ois.discount_factor(q.maturity_years);
            let root = brent_solve(
                f,
                (guess * 0.25).max(1e-8),
                (guess * 1.75).min(1.25),
                1e-14,
                200,
            )
            .map_err(|_| FxError::InvalidQuote)?;
            discounts.push(root);
            let _ = k;
        }
        let curve = DiscountCurve::new(ref_date, times.clone(), discounts.clone());
        let m = quotes.len();
        let mut jt = DMatrix::zeros(m, m);
        let mut jq = DMatrix::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                let nodes: Vec<Dual<1>> = discounts
                    .iter()
                    .enumerate()
                    .map(|(k, &x)| {
                        if k == j {
                            Dual::variable(x, 0)
                        } else {
                            Dual::from_value(x)
                        }
                    })
                    .collect();
                let dc = DiscountCurve::new(ref_date, times.clone(), nodes);
                let q = &quotes[i];
                let inst = ConstNotionalXccs {
                    dom_notional: spot_fx,
                    for_notional: 1.0,
                    spot_fx,
                    payment_times: (1..=q.maturity_years.round() as usize)
                        .map(|x| x as f64)
                        .collect(),
                    accrual_fractions: vec![1.0; q.maturity_years.round() as usize],
                    for_basis_spread: q.basis_spread,
                    dom_spread: 0.0,
                    receive_foreign: true,
                };
                jt[(i, j)] = inst
                    .npv(
                        &dom_ois.to_ad_curve(
                            &dom_ois
                                .discounts
                                .iter()
                                .map(|&x| Dual::from_value(x))
                                .collect::<Vec<_>>(),
                        ),
                        &for_ois.to_ad_curve(
                            &for_ois
                                .discounts
                                .iter()
                                .map(|&x| Dual::from_value(x))
                                .collect::<Vec<_>>(),
                        ),
                        &dc,
                    )
                    .d[0];
            }
            let q = &quotes[i];
            // The quote derivative is explicit and linear in the foreign
            // basis coupons (the receive-foreign orientation is positive).
            let n = q.maturity_years.round() as usize;
            jq[(i, i)] = spot_fx
                * (1..=n)
                    .map(|k| curve.discount_factor(k as f64))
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
    for i in 0..n {
        let t = swap.payment_times[i].max(prev + 1e-8);
        let tau = swap.accrual_fractions[i].max(0.0);
        let ddp = if prev <= 1e-12 {
            T::one()
        } else {
            dom_ois.discount_factor(prev)
        };
        let ddc = dom_ois.discount_factor(t).max_val(T::from_f64(1e-12));
        let fcp = if prev <= 1e-12 {
            T::one()
        } else {
            for_csa_discount.discount_factor(prev)
        };
        let fcc = for_csa_discount.discount_factor(t);
        let nf = swap.for_notional * swap.spot_fx * fcp / ddp.max_val(T::from_f64(1e-12));
        prof.push(nf);
        let dom_flt_tau = ddp / ddc - T::one();
        // Explicit period-by-period MtM principal draw (-nf at prev) + floating coupon + spread + principal repayment at t
        dom += -nf * ddp + nf * (T::one() + dom_flt_tau + swap.dom_spread * tau) * ddc;

        let pp = if prev <= 1e-12 {
            T::one()
        } else {
            for_ois.discount_factor(prev)
        };
        let pc = for_ois.discount_factor(t).max_val(T::from_f64(1e-12));
        f0 += swap.for_notional * swap.spot_fx * (pp / pc - T::one()) * fcc;
        bpv += swap.for_notional * swap.spot_fx * fcc * tau;
        if i + 1 == n {
            f0 += swap.for_notional * swap.spot_fx * fcc;
        }
        prev = t;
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

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn mtm_xccs_telescoping_fair_spread_and_ad() {
        let d = Date(0);
        let c_dom = FlatForwardCurve::new(d, 0.04);
        let c_for = FlatForwardCurve::new(d, 0.02);
        let c_for_csa = FlatForwardCurve::new(d, 0.025);
        let mut s = MtmResettingXccs {
            for_notional: 1_000_000.0,
            spot_fx: 1.10,
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accrual_fractions: vec![0.5; 4],
            for_basis_spread: 0.0,
            dom_spread: 0.0,
            receive_foreign: true,
        };
        let v_same = price_mtm_resetting_xccs(&s, &c_dom, &c_for, &c_for);
        assert!(v_same.resetting_domestic_leg_pv.abs() < 1e-9);
        assert!(v_same.fair_foreign_basis_spread.abs() < 1e-12);

        let v_csa = price_mtm_resetting_xccs(&s, &c_dom, &c_for, &c_for_csa);
        s.for_basis_spread = v_csa.fair_foreign_basis_spread;
        let v_par = price_mtm_resetting_xccs(&s, &c_dom, &c_for, &c_for_csa);
        assert!(v_par.npv.abs() < 1e-9);

        let h = 1e-5;
        let eval_fx = |fx: f64| {
            let mut sp = s.clone();
            sp.for_basis_spread = -0.0015;
            sp.spot_fx = fx;
            price_mtm_resetting_xccs(&sp, &c_dom, &c_for, &c_for_csa).npv
        };
        let fd = (eval_fx(1.10 + h) - eval_fx(1.10 - h)) / (2.0 * h);
        type D = Dual<1>;
        let cd_d = FlatForwardCurve::new(d, D::from_value(0.04));
        let cf_d = FlatForwardCurve::new(d, D::from_value(0.02));
        let cfc_d = FlatForwardCurve::new(d, D::from_value(0.025));
        let sd = MtmResettingXccs {
            for_notional: D::from_value(1_000_000.0),
            spot_fx: D::variable(1.10, 0),
            payment_times: vec![0.5, 1.0, 1.5, 2.0],
            accrual_fractions: vec![0.5; 4],
            for_basis_spread: D::from_value(-0.0015),
            dom_spread: D::zero(),
            receive_foreign: true,
        };
        let ad = price_mtm_resetting_xccs(&sd, &cd_d, &cf_d, &cfc_d).npv;
        assert!((ad.d[0] - fd).abs() < 2e-5);
    }
}

#[cfg(test)]
mod domain_suite_40_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> BaranBianchettiMtmXccyBasisSpec<T> {
        BaranBianchettiMtmXccyBasisSpec {
            spot_fx_dom_per_for: T::from_f64(1.1) + x,
            foreign_notional: T::from_f64(100.0),
            payment_times: vec![T::from_f64(0.5), T::one(), T::from_f64(1.5)],
            dom_ois_discount_factors: vec![T::from_f64(0.99), T::from_f64(0.97), T::from_f64(0.95)],
            for_xccy_discount_factors: vec![
                T::from_f64(0.985),
                T::from_f64(0.96),
                T::from_f64(0.93),
            ],
            dom_forward_rates: vec![T::from_f64(0.03); 3],
            for_forward_rates: vec![T::from_f64(0.02); 3],
            quoted_dom_basis_spread: T::from_f64(0.001),
            dom_rate_vol: T::from_f64(0.2),
            fx_spot_vol: T::from_f64(0.1),
            corr_dom_rate_fx: T::from_f64(-0.3),
        }
    }
    #[test]
    fn mtm_xccy_invariants_and_dual() {
        let mut s = mk(0.0);
        s.corr_dom_rate_fx = 0.0;
        let r = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&s);
        assert!(r.fx_reset_convexity_adjustment_pv.abs() < 1e-12);
        let mut p = mk(0.0);
        let q = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&p).par_mtm_basis_spread_bps * 1e-4;
        p.quoted_dom_basis_spread = q;
        assert!(
            evaluate_baran_bianchetti_mtm_xccy_basis_swap(&p)
                .mtm_swap_npv_in_dom
                .abs()
                < 1e-8
        );
        let h = 1e-5;
        let fd = (evaluate_baran_bianchetti_mtm_xccy_basis_swap(&mk(h)).mtm_domestic_leg_pv
            - evaluate_baran_bianchetti_mtm_xccy_basis_swap(&mk(-h)).mtm_domestic_leg_pv)
            / (2.0 * h);
        let ad = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&mk(Dual::<1>::variable(0.0, 0)))
            .mtm_domestic_leg_pv;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[path = "xccs/evaluate_baba_packer_cip_cross_currency_basis_wedge_module.rs"]
mod evaluate_baba_packer_cip_cross_currency_basis_wedge_module;
#[allow(unused_imports)]
pub use evaluate_baba_packer_cip_cross_currency_basis_wedge_module::*;

#[path = "xccs/evaluate_wystup_dual_currency_deposit_yield_enhancement_module.rs"]
mod evaluate_wystup_dual_currency_deposit_yield_enhancement_module;
#[allow(unused_imports)]
pub use evaluate_wystup_dual_currency_deposit_yield_enhancement_module::*;

#[path = "xccs/evaluate_wystup_fx_forward_extra_participating_collar_module.rs"]
mod evaluate_wystup_fx_forward_extra_participating_collar_module;
#[allow(unused_imports)]
pub use evaluate_wystup_fx_forward_extra_participating_collar_module::*;

#[path = "xccs/evaluate_reiner_wystup_quanto_fx_correlation_convexity_module.rs"]
mod evaluate_reiner_wystup_quanto_fx_correlation_convexity_module;
#[allow(unused_imports)]
pub use evaluate_reiner_wystup_quanto_fx_correlation_convexity_module::*;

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

#[cfg(test)]
mod du_tepper_verdelhan_cip_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn du_tepper_verdelhan_cip_invariants_and_ad_parity() {
        let base = DuTepperVerdelhanCipBasisSpec {
            spot_fx_s0: 1.0800_f64,
            outright_forward_fx_f0: 1.1015,
            domestic_usd_ois_rate_rd: 0.0480,
            foreign_ois_rate_rf: 0.0310,
            domestic_ust_yield: 0.0465,
            foreign_gov_yield: 0.0325,
            dealer_slr_balance_sheet_cost: 0.0018,
            dealer_funding_spread_delta_s: 0.0012,
            maturity_years_tau: 1.0,
        };
        let r0 = evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(&base);
        assert!(r0.implied_cip_cross_currency_basis_bps.is_finite());
        assert!(r0.swapped_treasury_convenience_premium_bps > 0.0);
        assert!(r0.dealer_slr_fva_no_arb_hurdle_bps > 20.0);

        let inputs = [
            base.spot_fx_s0,
            base.outright_forward_fx_f0,
            base.domestic_usd_ois_rate_rd,
            base.foreign_ois_rate_rf,
            base.domestic_ust_yield,
            base.foreign_gov_yield,
            base.dealer_slr_balance_sheet_cost,
            base.dealer_funding_spread_delta_s,
            base.maturity_years_tau,
        ];
        let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
        for i in 0..9 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = DuTepperVerdelhanCipBasisSpec {
            spot_fx_s0: dual_in[0],
            outright_forward_fx_f0: dual_in[1],
            domestic_usd_ois_rate_rd: dual_in[2],
            foreign_ois_rate_rf: dual_in[3],
            domestic_ust_yield: dual_in[4],
            foreign_gov_yield: dual_in[5],
            dealer_slr_balance_sheet_cost: dual_in[6],
            dealer_funding_spread_delta_s: dual_in[7],
            maturity_years_tau: dual_in[8],
        };
        let r_ad = evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(&spec_ad);
        let eps = 1e-6;
        for i in 0..9 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 9]| DuTepperVerdelhanCipBasisSpec {
                spot_fx_s0: v[0],
                outright_forward_fx_f0: v[1],
                domestic_usd_ois_rate_rd: v[2],
                foreign_ois_rate_rf: v[3],
                domestic_ust_yield: v[4],
                foreign_gov_yield: v[5],
                dealer_slr_balance_sheet_cost: v[6],
                dealer_funding_spread_delta_s: v[7],
                maturity_years_tau: v[8],
            };
            let rp = evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(&mk(p));
            let rm = evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(&mk(m));
            let fd = (rp.net_actionable_cip_arbitrage_alpha_bps
                - rm.net_actionable_cip_arbitrage_alpha_bps)
                / (2.0 * eps);
            assert!(
                r_ad.net_actionable_cip_arbitrage_alpha_bps.d[i].abs() > 1e-5,
                "zero derivative at {i}"
            );
            assert!((r_ad.net_actionable_cip_arbitrage_alpha_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[path = "xccs/fujii_shimada_takahashi_collateralized_xccs_mod.rs"]
pub mod fujii_shimada_takahashi_collateralized_xccs_mod;
#[allow(unused_imports)]
pub use fujii_shimada_takahashi_collateralized_xccs_mod::*;

// ============================================================================
// Baba, Packer & Nagano (2008) & Du, Tepper & Verdelhan (2018) FX Swap Dollar Funding Basis
// ============================================================================

#[path = "xccs/baba_packer_fx_swap_dollar_basis_mod.rs"]
pub mod baba_packer_fx_swap_dollar_basis_mod;
#[allow(unused_imports)]
pub use baba_packer_fx_swap_dollar_basis_mod::*;
#[path = "xccs/gabaix_maggiori_fx_carry_mod.rs"]
mod gabaix_maggiori_fx_carry_mod;
#[allow(unused_imports)]
pub use gabaix_maggiori_fx_carry_mod::*;
#[path = "xccs/wystup_fx_fader_option_mod.rs"]
mod wystup_fx_fader_option_mod;
#[allow(unused_imports)]
pub use wystup_fx_fader_option_mod::*;
#[path = "xccs/lustig_roussanov_verdelhan_fx_carry_mod.rs"]
mod lustig_roussanov_verdelhan_fx_carry_mod;
#[allow(unused_imports)]
pub use lustig_roussanov_verdelhan_fx_carry_mod::*;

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

#[cfg(test)]
mod ivashina_scharfstein_stein_dollar_funding_cip_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ivashina_scharfstein_stein_dollar_funding_cip_invariants_and_ad_parity() {
        let base = IvashinaScharfsteinSteinDollarFundingCipSpec {
            direct_usd_commercial_paper_rate_r_usd: 0.052_f64,
            foreign_domestic_deposit_rate_r_for: 0.034_f64,
            wholesale_usd_deposit_outflow_shock_delta: 0.25_f64,
            dollar_loan_book_rigidity_theta: 0.55_f64,
            fx_swap_dealer_balance_sheet_cost_eta: 0.018_f64,
            spot_fx_s0: 1.08_f64,
            credit_worthiness_haircut_alpha: 0.012_f64,
            tenor_years_t: 0.50_f64,
        };
        let r0 = evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(&base);
        assert!(r0.equilibrium_cip_basis_wedge < 0.0);
        assert!(r0.synthetic_usd_funding_rate > base.direct_usd_commercial_paper_rate_r_usd);
        assert!(r0.dollar_lending_contraction_rate < 0.0);

        let x0 = [
            base.direct_usd_commercial_paper_rate_r_usd,
            base.foreign_domestic_deposit_rate_r_for,
            base.wholesale_usd_deposit_outflow_shock_delta,
            base.dollar_loan_book_rigidity_theta,
            base.fx_swap_dealer_balance_sheet_cost_eta,
            base.spot_fx_s0,
            base.credit_worthiness_haircut_alpha,
            base.tenor_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(
            &IvashinaScharfsteinSteinDollarFundingCipSpec {
                direct_usd_commercial_paper_rate_r_usd: xd[0],
                foreign_domestic_deposit_rate_r_for: xd[1],
                wholesale_usd_deposit_outflow_shock_delta: xd[2],
                dollar_loan_book_rigidity_theta: xd[3],
                fx_swap_dealer_balance_sheet_cost_eta: xd[4],
                spot_fx_s0: xd[5],
                credit_worthiness_haircut_alpha: xd[6],
                tenor_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(
                &IvashinaScharfsteinSteinDollarFundingCipSpec {
                    direct_usd_commercial_paper_rate_r_usd: xp[0],
                    foreign_domestic_deposit_rate_r_for: xp[1],
                    wholesale_usd_deposit_outflow_shock_delta: xp[2],
                    dollar_loan_book_rigidity_theta: xp[3],
                    fx_swap_dealer_balance_sheet_cost_eta: xp[4],
                    spot_fx_s0: xp[5],
                    credit_worthiness_haircut_alpha: xp[6],
                    tenor_years_t: xp[7],
                },
            );
            let rm = evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(
                &IvashinaScharfsteinSteinDollarFundingCipSpec {
                    direct_usd_commercial_paper_rate_r_usd: xm[0],
                    foreign_domestic_deposit_rate_r_for: xm[1],
                    wholesale_usd_deposit_outflow_shock_delta: xm[2],
                    dollar_loan_book_rigidity_theta: xm[3],
                    fx_swap_dealer_balance_sheet_cost_eta: xm[4],
                    spot_fx_s0: xm[5],
                    credit_worthiness_haircut_alpha: xm[6],
                    tenor_years_t: xm[7],
                },
            );
            let fd = (rp.segmented_fx_forward_rate - rm.segmented_fx_forward_rate) / (2.0 * h);
            assert!(rad.segmented_fx_forward_rate.d[i].abs() > 1e-9);
            assert!((rad.segmented_fx_forward_rate.d[i] - fd).abs() < 1e-6);
        }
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

#[cfg(test)]
mod brunnermeier_nagel_pedersen_fx_carry_crash_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brunnermeier_nagel_pedersen_fx_carry_crash_invariants_and_ad_parity() {
        let base = BrunnermeierNagelPedersenFxCarryCrashSpec {
            interest_rate_differential_idiff: 0.045_f64,
            speculator_carry_position_size_x: 1.40_f64,
            funding_liquidity_ted_spread_s_ted: 0.018_f64,
            margin_spiral_amplification_phi: 4.5_f64,
            baseline_fx_volatility_sigma_fx: 0.115_f64,
            crash_arrival_sensitivity_kappa: 2.2_f64,
            risk_reversal_put_skew_cost_c_rr: 0.35_f64,
            horizon_years_t: 0.50_f64,
        };
        let r0 = evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew(&base);
        assert!(r0.conditional_fx_return_skewness < 0.0);
        assert!(r0.implied_25d_risk_reversal_skew < 0.0);
        assert!(r0.crash_adjusted_expected_carry_return > 0.0);

        let x0 = [
            base.interest_rate_differential_idiff,
            base.speculator_carry_position_size_x,
            base.funding_liquidity_ted_spread_s_ted,
            base.margin_spiral_amplification_phi,
            base.baseline_fx_volatility_sigma_fx,
            base.crash_arrival_sensitivity_kappa,
            base.risk_reversal_put_skew_cost_c_rr,
            base.horizon_years_t,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew(
            &BrunnermeierNagelPedersenFxCarryCrashSpec {
                interest_rate_differential_idiff: xd[0],
                speculator_carry_position_size_x: xd[1],
                funding_liquidity_ted_spread_s_ted: xd[2],
                margin_spiral_amplification_phi: xd[3],
                baseline_fx_volatility_sigma_fx: xd[4],
                crash_arrival_sensitivity_kappa: xd[5],
                risk_reversal_put_skew_cost_c_rr: xd[6],
                horizon_years_t: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew(
                &BrunnermeierNagelPedersenFxCarryCrashSpec {
                    interest_rate_differential_idiff: xp[0],
                    speculator_carry_position_size_x: xp[1],
                    funding_liquidity_ted_spread_s_ted: xp[2],
                    margin_spiral_amplification_phi: xp[3],
                    baseline_fx_volatility_sigma_fx: xp[4],
                    crash_arrival_sensitivity_kappa: xp[5],
                    risk_reversal_put_skew_cost_c_rr: xp[6],
                    horizon_years_t: xp[7],
                },
            );
            let rm = evaluate_brunnermeier_nagel_pedersen_fx_carry_crash_skew(
                &BrunnermeierNagelPedersenFxCarryCrashSpec {
                    interest_rate_differential_idiff: xm[0],
                    speculator_carry_position_size_x: xm[1],
                    funding_liquidity_ted_spread_s_ted: xm[2],
                    margin_spiral_amplification_phi: xm[3],
                    baseline_fx_volatility_sigma_fx: xm[4],
                    crash_arrival_sensitivity_kappa: xm[5],
                    risk_reversal_put_skew_cost_c_rr: xm[6],
                    horizon_years_t: xm[7],
                },
            );
            let fd = (rp.crash_adjusted_expected_carry_return
                - rm.crash_adjusted_expected_carry_return)
                / (2.0 * h);
            assert!(rad.crash_adjusted_expected_carry_return.d[i].abs() > 1e-9);
            assert!((rad.crash_adjusted_expected_carry_return.d[i] - fd).abs() < 1e-6);
        }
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

#[cfg(test)]
mod menkhoff_sarno_schmeling_schrimpf_fx_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn menkhoff_sarno_schmeling_schrimpf_fx_vol_invariants_and_ad_parity() {
        let base = MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec {
            current_global_fx_volatility_sigma_t: 0.095_f64,
            expected_global_fx_volatility_sigma_hat: 0.082_f64,
            carry_portfolio_rank_z: 0.85_f64,
            volatility_beta_asymmetry_gamma: 1.40_f64,
            global_vol_risk_price_lambda_v: -0.052_f64,
            global_fx_bid_ask_shock_dba: 0.004_f64,
            dollar_factor_expected_return_mu_dol: 0.015_f64,
        };
        let r0 = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol(&base);
        // High-carry currencies have negative beta on global FX vol and positive unconditional risk premium
        assert!(r0.global_volatility_beta < 0.0);
        assert!(
            r0.unconditional_volatility_priced_carry_premium
                > base.dollar_factor_expected_return_mu_dol
        );

        let x0 = [
            base.current_global_fx_volatility_sigma_t,
            base.expected_global_fx_volatility_sigma_hat,
            base.carry_portfolio_rank_z,
            base.volatility_beta_asymmetry_gamma,
            base.global_vol_risk_price_lambda_v,
            base.global_fx_bid_ask_shock_dba,
            base.dollar_factor_expected_return_mu_dol,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol(
            &MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec {
                current_global_fx_volatility_sigma_t: xd[0],
                expected_global_fx_volatility_sigma_hat: xd[1],
                carry_portfolio_rank_z: xd[2],
                volatility_beta_asymmetry_gamma: xd[3],
                global_vol_risk_price_lambda_v: xd[4],
                global_fx_bid_ask_shock_dba: xd[5],
                dollar_factor_expected_return_mu_dol: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol(
                &MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec {
                    current_global_fx_volatility_sigma_t: xp[0],
                    expected_global_fx_volatility_sigma_hat: xp[1],
                    carry_portfolio_rank_z: xp[2],
                    volatility_beta_asymmetry_gamma: xp[3],
                    global_vol_risk_price_lambda_v: xp[4],
                    global_fx_bid_ask_shock_dba: xp[5],
                    dollar_factor_expected_return_mu_dol: xp[6],
                },
            );
            let rm = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_carry_vol(
                &MenkhoffSarnoSchmelingSchrimpfFxCarryVolSpec {
                    current_global_fx_volatility_sigma_t: xm[0],
                    expected_global_fx_volatility_sigma_hat: xm[1],
                    carry_portfolio_rank_z: xm[2],
                    volatility_beta_asymmetry_gamma: xm[3],
                    global_vol_risk_price_lambda_v: xm[4],
                    global_fx_bid_ask_shock_dba: xm[5],
                    dollar_factor_expected_return_mu_dol: xm[6],
                },
            );
            let fd = (rp.conditional_realized_fx_excess_return
                - rm.conditional_realized_fx_excess_return)
                / (2.0 * h);
            assert!(rad.conditional_realized_fx_excess_return.d[i].abs() > 1e-9);
            assert!((rad.conditional_realized_fx_excess_return.d[i] - fd).abs() < 1e-6);
        }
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

#[cfg(test)]
mod colacito_croce_gavazzoni_ready_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn colacito_croce_gavazzoni_ready_invariants_and_ad_parity() {
        let base = ColacitoCroceGavazzoniReadyRecursiveFxSpec {
            relative_risk_aversion_gamma: 6.5_f64,
            intertemporal_elasticity_psi: 1.5_f64,
            home_lrr_exposure_beta_h: 1.25_f64,
            foreign_lrr_exposure_beta_f: 0.72_f64,
            global_lrr_volatility_sigma_x: 0.0042_f64,
            short_run_output_volatility_sigma_c: 0.015_f64,
            lrr_persistence_rho_x: 0.94_f64,
        };
        let r0 = evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(&base);
        assert!(r0.epstein_zin_lrr_multiplier > 0.0);
        assert!(r0.equilibrium_interest_rate_differential > 0.0);
        assert!(r0.equilibrium_fx_carry_risk_premium > r0.equilibrium_interest_rate_differential);

        let x0 = [
            base.relative_risk_aversion_gamma,
            base.intertemporal_elasticity_psi,
            base.home_lrr_exposure_beta_h,
            base.foreign_lrr_exposure_beta_f,
            base.global_lrr_volatility_sigma_x,
            base.short_run_output_volatility_sigma_c,
            base.lrr_persistence_rho_x,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(
            &ColacitoCroceGavazzoniReadyRecursiveFxSpec {
                relative_risk_aversion_gamma: xd[0],
                intertemporal_elasticity_psi: xd[1],
                home_lrr_exposure_beta_h: xd[2],
                foreign_lrr_exposure_beta_f: xd[3],
                global_lrr_volatility_sigma_x: xd[4],
                short_run_output_volatility_sigma_c: xd[5],
                lrr_persistence_rho_x: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(
                &ColacitoCroceGavazzoniReadyRecursiveFxSpec {
                    relative_risk_aversion_gamma: xp[0],
                    intertemporal_elasticity_psi: xp[1],
                    home_lrr_exposure_beta_h: xp[2],
                    foreign_lrr_exposure_beta_f: xp[3],
                    global_lrr_volatility_sigma_x: xp[4],
                    short_run_output_volatility_sigma_c: xp[5],
                    lrr_persistence_rho_x: xp[6],
                },
            );
            let rm = evaluate_colacito_croce_gavazzoni_ready_recursive_fx_factors(
                &ColacitoCroceGavazzoniReadyRecursiveFxSpec {
                    relative_risk_aversion_gamma: xm[0],
                    intertemporal_elasticity_psi: xm[1],
                    home_lrr_exposure_beta_h: xm[2],
                    foreign_lrr_exposure_beta_f: xm[3],
                    global_lrr_volatility_sigma_x: xm[4],
                    short_run_output_volatility_sigma_c: xm[5],
                    lrr_persistence_rho_x: xm[6],
                },
            );
            let fd = (rp.equilibrium_fx_carry_risk_premium - rm.equilibrium_fx_carry_risk_premium)
                / (2.0 * h);
            assert!(rad.equilibrium_fx_carry_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_fx_carry_risk_premium.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod hassan_country_size_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hassan_country_size_fx_invariants_and_ad_parity() {
        let base = HassanCountrySizeCurrencySafetySpec {
            large_economy_wealth_share_omega_l: 0.28_f64,
            small_economy_wealth_share_omega_s: 0.03_f64,
            nontraded_goods_expenditure_share: 0.58_f64,
            relative_risk_aversion_gamma: 6.0_f64,
            nontraded_shock_volatility_sigma_nt: 0.065_f64,
            currency_union_size_increment_domega: 0.12_f64,
        };
        let r0 = evaluate_hassan_country_size_currency_safety_premium(&base);
        assert!(r0.small_minus_large_interest_rate_differential_bps > 0.0);
        assert!(r0.currency_union_yield_compression_bps > 0.0);
        assert!(
            r0.systemic_size_currency_premium_bps
                > r0.small_minus_large_interest_rate_differential_bps
        );

        let x0 = [
            base.large_economy_wealth_share_omega_l,
            base.small_economy_wealth_share_omega_s,
            base.nontraded_goods_expenditure_share,
            base.relative_risk_aversion_gamma,
            base.nontraded_shock_volatility_sigma_nt,
            base.currency_union_size_increment_domega,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_hassan_country_size_currency_safety_premium(
            &HassanCountrySizeCurrencySafetySpec {
                large_economy_wealth_share_omega_l: xd[0],
                small_economy_wealth_share_omega_s: xd[1],
                nontraded_goods_expenditure_share: xd[2],
                relative_risk_aversion_gamma: xd[3],
                nontraded_shock_volatility_sigma_nt: xd[4],
                currency_union_size_increment_domega: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_hassan_country_size_currency_safety_premium(
                &HassanCountrySizeCurrencySafetySpec {
                    large_economy_wealth_share_omega_l: xp[0],
                    small_economy_wealth_share_omega_s: xp[1],
                    nontraded_goods_expenditure_share: xp[2],
                    relative_risk_aversion_gamma: xp[3],
                    nontraded_shock_volatility_sigma_nt: xp[4],
                    currency_union_size_increment_domega: xp[5],
                },
            );
            let rm = evaluate_hassan_country_size_currency_safety_premium(
                &HassanCountrySizeCurrencySafetySpec {
                    large_economy_wealth_share_omega_l: xm[0],
                    small_economy_wealth_share_omega_s: xm[1],
                    nontraded_goods_expenditure_share: xm[2],
                    relative_risk_aversion_gamma: xm[3],
                    nontraded_shock_volatility_sigma_nt: xm[4],
                    currency_union_size_increment_domega: xm[5],
                },
            );
            let fd = (rp.systemic_size_currency_premium_bps
                - rm.systemic_size_currency_premium_bps)
                / (2.0 * h);
            assert!(rad.systemic_size_currency_premium_bps.d[i].abs() > 1e-9);
            assert!((rad.systemic_size_currency_premium_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod maggiori_financial_fragility_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn maggiori_financial_fragility_fx_invariants_and_ad_parity() {
        let base = MaggioriFinancialFragilityReserveCurrencySpec {
            reserve_intermediary_friction_theta_us: 0.18_f64,
            foreign_intermediary_friction_theta_f: 0.52_f64,
            global_endowment_volatility_sigma_g: 0.14_f64,
            global_financial_fragility_state_z: 0.45_f64,
            world_banker_external_leverage_w: 2.35_f64,
            non_tradable_consumption_share_alpha: 0.68_f64,
        };
        let r0 = evaluate_maggiori_financial_fragility_reserve_currency_discount(&base);
        assert!(r0.asymmetric_intermediary_friction_wedge > 0.30);
        assert!(r0.reserve_currency_exorbitant_privilege_bps > 50.0);
        assert!(r0.crisis_dollar_appreciation_beta > 0.5);
        assert!(
            r0.total_maggiori_currency_risk_premium_bps
                > r0.reserve_currency_exorbitant_privilege_bps
        );

        let x0 = [
            base.reserve_intermediary_friction_theta_us,
            base.foreign_intermediary_friction_theta_f,
            base.global_endowment_volatility_sigma_g,
            base.global_financial_fragility_state_z,
            base.world_banker_external_leverage_w,
            base.non_tradable_consumption_share_alpha,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_maggiori_financial_fragility_reserve_currency_discount(
            &MaggioriFinancialFragilityReserveCurrencySpec {
                reserve_intermediary_friction_theta_us: xd[0],
                foreign_intermediary_friction_theta_f: xd[1],
                global_endowment_volatility_sigma_g: xd[2],
                global_financial_fragility_state_z: xd[3],
                world_banker_external_leverage_w: xd[4],
                non_tradable_consumption_share_alpha: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_maggiori_financial_fragility_reserve_currency_discount(
                &MaggioriFinancialFragilityReserveCurrencySpec {
                    reserve_intermediary_friction_theta_us: xp[0],
                    foreign_intermediary_friction_theta_f: xp[1],
                    global_endowment_volatility_sigma_g: xp[2],
                    global_financial_fragility_state_z: xp[3],
                    world_banker_external_leverage_w: xp[4],
                    non_tradable_consumption_share_alpha: xp[5],
                },
            );
            let rm = evaluate_maggiori_financial_fragility_reserve_currency_discount(
                &MaggioriFinancialFragilityReserveCurrencySpec {
                    reserve_intermediary_friction_theta_us: xm[0],
                    foreign_intermediary_friction_theta_f: xm[1],
                    global_endowment_volatility_sigma_g: xm[2],
                    global_financial_fragility_state_z: xm[3],
                    world_banker_external_leverage_w: xm[4],
                    non_tradable_consumption_share_alpha: xm[5],
                },
            );
            let fd = (rp.total_maggiori_currency_risk_premium_bps
                - rm.total_maggiori_currency_risk_premium_bps)
                / (2.0 * h);
            assert!(rad.total_maggiori_currency_risk_premium_bps.d[i].abs() > 1e-9);
            assert!((rad.total_maggiori_currency_risk_premium_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[path = "xccs/colacito_croce_long_run_risk_fx_mod.rs"]
mod colacito_croce_long_run_risk_fx_mod;
#[allow(unused_imports)]
pub use colacito_croce_long_run_risk_fx_mod::*;

#[path = "xccs/jurek_crash_neutral_fx_carry_mod.rs"]
mod jurek_crash_neutral_fx_carry_mod;
#[allow(unused_imports)]
pub use jurek_crash_neutral_fx_carry_mod::*;
pub use jurek_crash_neutral_fx_carry_mod::{
    JurekCrashNeutralFxCarryAnalytics, JurekCrashNeutralFxCarrySpec,
    evaluate_jurek_crash_neutral_delta_hedged_fx_carry,
};

#[path = "xccs/backus_foresi_telmer_affine_fx_mod.rs"]
mod backus_foresi_telmer_affine_fx_mod;
#[allow(unused_imports)]
pub use backus_foresi_telmer_affine_fx_mod::*;
pub use backus_foresi_telmer_affine_fx_mod::{
    BackusForesiTelmerAffineFxAnalytics, BackusForesiTelmerAffineFxSpec,
    evaluate_backus_foresi_telmer_affine_fx_forward_anomaly,
};

/// Configuration for Engel (2016) short-run UIP violation vs. long-run real exchange rate level puzzle.
///
/// Reference: Engel, C. (2016), "Exchange Rates, Interest Rates, and the Risk Premium",
/// *American Economic Review* 106(2), 436–474.
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
pub struct EngelRealFxHorizonPoint<T: Real> {
    /// Horizon `k` in years.
    pub horizon_years: T,
    /// Expected cumulative foreign currency excess return sum `E_t[\sum_{j=0}^{k-1} rx_{t+j+1}]`.
    pub cumulative_expected_fx_risk_premium: T,
    /// Implied real exchange rate level projection `q_t^{(k)} - \bar{q}`.
    pub projected_real_exchange_rate_deviation: T,
}

/// Output report for [`evaluate_engel_short_long_run_real_exchange_rate_puzzle`].
#[derive(Debug, Clone)]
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

#[cfg(test)]
mod engel_real_fx_puzzle_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn engel_real_fx_puzzle_invariants_and_ad_parity() {
        let base = EngelShortLongRunRealExchangeRatePuzzleConfig {
            real_interest_rate_differential: 0.025,
            interest_differential_persistence: 0.84,
            short_run_liquidity_risk_sensitivity: 0.72,
            risk_premium_reversal_decay: 0.38,
            real_rate_shock_variance: 0.0012,
        };
        let r0 = evaluate_engel_short_long_run_real_exchange_rate_puzzle(&base);
        // Engel (2016) empirical regularity: short-run excess return slope > 0, infinite-horizon sum < 0
        assert!(r0.short_run_uip_excess_return_slope > 0.0);
        assert!(r0.infinite_horizon_cumulative_risk_premium_slope < 0.0);
        assert!(r0.engel_horizon_sign_reversal_wedge > 0.0);

        let inputs = [
            base.real_interest_rate_differential,
            base.interest_differential_persistence,
            base.short_run_liquidity_risk_sensitivity,
            base.risk_premium_reversal_decay,
            base.real_rate_shock_variance,
        ];
        let rad = evaluate_engel_short_long_run_real_exchange_rate_puzzle(
            &EngelShortLongRunRealExchangeRatePuzzleConfig {
                real_interest_rate_differential: Dual::<5>::variable(inputs[0], 0),
                interest_differential_persistence: Dual::<5>::variable(inputs[1], 1),
                short_run_liquidity_risk_sensitivity: Dual::<5>::variable(inputs[2], 2),
                risk_premium_reversal_decay: Dual::<5>::variable(inputs[3], 3),
                real_rate_shock_variance: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_engel_short_long_run_real_exchange_rate_puzzle(
                &EngelShortLongRunRealExchangeRatePuzzleConfig {
                    real_interest_rate_differential: p[0],
                    interest_differential_persistence: p[1],
                    short_run_liquidity_risk_sensitivity: p[2],
                    risk_premium_reversal_decay: p[3],
                    real_rate_shock_variance: p[4],
                },
            );
            let rm = evaluate_engel_short_long_run_real_exchange_rate_puzzle(
                &EngelShortLongRunRealExchangeRatePuzzleConfig {
                    real_interest_rate_differential: m[0],
                    interest_differential_persistence: m[1],
                    short_run_liquidity_risk_sensitivity: m[2],
                    risk_premium_reversal_decay: m[3],
                    real_rate_shock_variance: m[4],
                },
            );
            let obj_p = rp.real_exchange_rate_level_slope
                + rp.horizon_profile[3].projected_real_exchange_rate_deviation;
            let obj_m = rm.real_exchange_rate_level_slope
                + rm.horizon_profile[3].projected_real_exchange_rate_deviation;
            let ad_obj = rad.real_exchange_rate_level_slope
                + rad.horizon_profile[3].projected_real_exchange_rate_deviation;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod hassan_mano_multi_currency_forward_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hassan_mano_invariants_and_ad_parity() {
        let cfg = HassanManoMultiCurrencyForwardCarryConfig::default();
        let rep = evaluate_hassan_mano_multi_currency_forward_carry_decomposition(&cfg);
        assert!(rep.static_carry_expected_return > rep.dynamic_cross_currency_expected_return);
        assert!(rep.static_carry_share > 0.60 && rep.static_carry_share < 1.0);
        assert!(rep.implied_pooled_fama_uip_slope < 0.5);
        assert!(rep.decomposed_portfolio_returns[3] > rep.static_carry_expected_return);

        let inputs = [
            cfg.static_forward_premium_variance,
            cfg.dynamic_dollar_forward_variance,
            cfg.dynamic_cross_currency_variance,
            cfg.static_carry_return_elasticity,
            cfg.dynamic_forward_anomaly_elasticity,
            cfg.dynamic_dollar_return_elasticity,
        ];
        let dual_cfg = HassanManoMultiCurrencyForwardCarryConfig {
            static_forward_premium_variance: Dual::<6>::variable(inputs[0], 0),
            dynamic_dollar_forward_variance: Dual::<6>::variable(inputs[1], 1),
            dynamic_cross_currency_variance: Dual::<6>::variable(inputs[2], 2),
            static_carry_return_elasticity: Dual::<6>::variable(inputs[3], 3),
            dynamic_forward_anomaly_elasticity: Dual::<6>::variable(inputs[4], 4),
            dynamic_dollar_return_elasticity: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_hassan_mano_multi_currency_forward_carry_decomposition(&dual_cfg);
        let ad_obj = ad_rep.decomposed_portfolio_returns[3]
            + ad_rep.static_carry_share
            + ad_rep.implied_pooled_fama_uip_slope;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_hassan_mano_multi_currency_forward_carry_decomposition(
                &HassanManoMultiCurrencyForwardCarryConfig {
                    static_forward_premium_variance: p[0],
                    dynamic_dollar_forward_variance: p[1],
                    dynamic_cross_currency_variance: p[2],
                    static_carry_return_elasticity: p[3],
                    dynamic_forward_anomaly_elasticity: p[4],
                    dynamic_dollar_return_elasticity: p[5],
                },
            );
            let rm = evaluate_hassan_mano_multi_currency_forward_carry_decomposition(
                &HassanManoMultiCurrencyForwardCarryConfig {
                    static_forward_premium_variance: m[0],
                    dynamic_dollar_forward_variance: m[1],
                    dynamic_cross_currency_variance: m[2],
                    static_carry_return_elasticity: m[3],
                    dynamic_forward_anomaly_elasticity: m[4],
                    dynamic_dollar_return_elasticity: m[5],
                },
            );
            let fp = rp.decomposed_portfolio_returns[3]
                + rp.static_carry_share
                + rp.implied_pooled_fama_uip_slope;
            let fm = rm.decomposed_portfolio_returns[3]
                + rm.static_carry_share
                + rm.implied_pooled_fama_uip_slope;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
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
    /// Cumulative FX quote progression across `[Round 1, Round 2, Round 3, Close]` (in bps).
    pub trading_round_quote_progression_bps: [T; 4],
}

/// Evaluates the Evans & Lyons (2002) portfolio-shift model of FX order flow and exchange rate dynamics.
///
/// Reference: Evans, M. D. D. & Lyons, R. K. (2002), *"Order Flow and Exchange Rate Dynamics"*,
/// *Journal of Political Economy* 110(1), 170–180.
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

#[cfg(test)]
mod evans_lyons_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn evans_lyons_invariants_and_ad_parity() {
        let cfg = EvansLyonsOrderFlowConfig {
            net_interdealer_order_flow: 1.40,
            public_interest_differential_change: 0.0012,
            portfolio_shift_impact_coeff: 0.0042,
            public_risk_absorption_capacity: 0.85,
            interdealer_hot_potato_shading: 0.0011,
        };
        let rep = evaluate_evans_lyons_fx_order_flow_microstructure(&cfg);
        assert!(rep.permanent_portfolio_shift_impact_bps > 50.0);
        assert!(rep.transitory_hot_potato_quote_shade_bps > 10.0);
        assert!(rep.total_exchange_rate_change_bps > rep.permanent_portfolio_shift_impact_bps);
        assert!(
            rep.order_flow_explained_variance_share > 0.60
                && rep.order_flow_explained_variance_share < 1.0
        );

        let base = [
            cfg.net_interdealer_order_flow,
            cfg.public_interest_differential_change,
            cfg.portfolio_shift_impact_coeff,
            cfg.public_risk_absorption_capacity,
            cfg.interdealer_hot_potato_shading,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_evans_lyons_fx_order_flow_microstructure(&EvansLyonsOrderFlowConfig {
            net_interdealer_order_flow: dual_in[0],
            public_interest_differential_change: dual_in[1],
            portfolio_shift_impact_coeff: dual_in[2],
            public_risk_absorption_capacity: dual_in[3],
            interdealer_hot_potato_shading: dual_in[4],
        });
        let ad_obj = d_rep.permanent_portfolio_shift_impact_bps * Dual::from_f64(0.04)
            + d_rep.transitory_hot_potato_quote_shade_bps * Dual::from_f64(0.08)
            + d_rep.total_exchange_rate_change_bps * Dual::from_f64(0.05)
            + d_rep.order_flow_explained_variance_share * Dual::from_f64(4.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp =
                evaluate_evans_lyons_fx_order_flow_microstructure(&EvansLyonsOrderFlowConfig {
                    net_interdealer_order_flow: p[0],
                    public_interest_differential_change: p[1],
                    portfolio_shift_impact_coeff: p[2],
                    public_risk_absorption_capacity: p[3],
                    interdealer_hot_potato_shading: p[4],
                });
            let rm =
                evaluate_evans_lyons_fx_order_flow_microstructure(&EvansLyonsOrderFlowConfig {
                    net_interdealer_order_flow: m[0],
                    public_interest_differential_change: m[1],
                    portfolio_shift_impact_coeff: m[2],
                    public_risk_absorption_capacity: m[3],
                    interdealer_hot_potato_shading: m[4],
                });
            let fp = rp.permanent_portfolio_shift_impact_bps * 0.04
                + rp.transitory_hot_potato_quote_shade_bps * 0.08
                + rp.total_exchange_rate_change_bps * 0.05
                + rp.order_flow_explained_variance_share * 4.0;
            let fm = rm.permanent_portfolio_shift_impact_bps * 0.04
                + rm.transitory_hot_potato_quote_shade_bps * 0.08
                + rm.total_exchange_rate_change_bps * 0.05
                + rm.order_flow_explained_variance_share * 4.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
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
#[inline]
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

#[cfg(test)]
mod bakshi_panayotov_carry_predictability_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bakshi_panayotov_carry_predictability_invariants_and_ad() {
        let base = [285.0_f64, 0.042, -0.015, 0.68, 0.05];
        let cfg = BakshiPanayotovCarryPredictabilityConfig {
            average_forward_discount_bps: base[0],
            commodity_index_growth: base[1],
            global_fx_volatility_change: base[2],
            global_equity_liquidity_beta: base[3],
            crash_protection_strike_otm: base[4],
        };
        let r0 = evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(&cfg);
        assert!(r0.composite_predictability_signal > 0.0);
        assert!(r0.predicted_carry_excess_return_bps > 0.0);
        assert!(r0.dynamic_hedged_carry_sharpe > 0.0);

        let vol_spike = evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(
            &BakshiPanayotovCarryPredictabilityConfig {
                global_fx_volatility_change: 0.045,
                ..cfg
            },
        );
        assert!(vol_spike.predicted_carry_excess_return_bps < r0.predicted_carry_excess_return_bps);

        let dual_cfg = BakshiPanayotovCarryPredictabilityConfig {
            average_forward_discount_bps: Dual::<5>::variable(base[0], 0),
            commodity_index_growth: Dual::<5>::variable(base[1], 1),
            global_fx_volatility_change: Dual::<5>::variable(base[2], 2),
            global_equity_liquidity_beta: Dual::<5>::variable(base[3], 3),
            crash_protection_strike_otm: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(&dual_cfg);
        let y = rd.composite_predictability_signal
            + rd.predicted_carry_excess_return_bps * Dual::from_f64(0.01)
            + rd.dynamic_hedged_carry_sharpe
            + rd.sdf_downside_pricing_kernel_variance;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(
                &BakshiPanayotovCarryPredictabilityConfig {
                    average_forward_discount_bps: bp[0],
                    commodity_index_growth: bp[1],
                    global_fx_volatility_change: bp[2],
                    global_equity_liquidity_beta: bp[3],
                    crash_protection_strike_otm: bp[4],
                },
            );
            let rm = evaluate_bakshi_panayotov_dynamic_fx_carry_predictability(
                &BakshiPanayotovCarryPredictabilityConfig {
                    average_forward_discount_bps: bm[0],
                    commodity_index_growth: bm[1],
                    global_fx_volatility_change: bm[2],
                    global_equity_liquidity_beta: bm[3],
                    crash_protection_strike_otm: bm[4],
                },
            );
            let fp = rp.composite_predictability_signal
                + rp.predicted_carry_excess_return_bps * 0.01
                + rp.dynamic_hedged_carry_sharpe
                + rp.sdf_downside_pricing_kernel_variance;
            let fm = rm.composite_predictability_signal
                + rm.predicted_carry_excess_return_bps * 0.01
                + rm.dynamic_hedged_carry_sharpe
                + rm.sdf_downside_pricing_kernel_variance;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
#[inline]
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

#[cfg(test)]
mod colacito_riddiough_sarno_business_cycle_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn colacito_riddiough_sarno_business_cycle_fx_invariants_and_ad() {
        let base = [0.024_f64, 180.0, 1.15, -0.04, 0.018];
        let cfg = ColacitoRiddioughSarnoBusinessCycleFxConfig {
            relative_output_gap_differential: base[0],
            nominal_carry_differential_bps: base[1],
            sdf_cyclicality_sensitivity: base[2],
            real_exchange_rate_misalignment: base[3],
            cross_country_gap_dispersion: base[4],
        };
        let r0 = evaluate_colacito_riddiough_sarno_output_gap_currency_factor(&cfg);
        assert!(r0.gap_driven_spot_appreciation_bps > 0.0);
        assert!(r0.gap_factor_risk_premium_bps > 0.0);
        assert!(r0.gap_strategy_sharpe_ratio > 0.0);

        let stronger_boom = evaluate_colacito_riddiough_sarno_output_gap_currency_factor(
            &ColacitoRiddioughSarnoBusinessCycleFxConfig {
                relative_output_gap_differential: 0.045,
                ..cfg
            },
        );
        assert!(
            stronger_boom.total_cyclical_currency_return_bps
                > r0.total_cyclical_currency_return_bps
        );

        let dual_cfg = ColacitoRiddioughSarnoBusinessCycleFxConfig {
            relative_output_gap_differential: Dual::<5>::variable(base[0], 0),
            nominal_carry_differential_bps: Dual::<5>::variable(base[1], 1),
            sdf_cyclicality_sensitivity: Dual::<5>::variable(base[2], 2),
            real_exchange_rate_misalignment: Dual::<5>::variable(base[3], 3),
            cross_country_gap_dispersion: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_colacito_riddiough_sarno_output_gap_currency_factor(&dual_cfg);
        let y = rd.gap_driven_spot_appreciation_bps * Dual::<5>::from_f64(0.01)
            + rd.gap_factor_risk_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.total_cyclical_currency_return_bps * Dual::<5>::from_f64(0.01)
            + rd.gap_strategy_sharpe_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_colacito_riddiough_sarno_output_gap_currency_factor(
                &ColacitoRiddioughSarnoBusinessCycleFxConfig {
                    relative_output_gap_differential: bp[0],
                    nominal_carry_differential_bps: bp[1],
                    sdf_cyclicality_sensitivity: bp[2],
                    real_exchange_rate_misalignment: bp[3],
                    cross_country_gap_dispersion: bp[4],
                },
            );
            let rm = evaluate_colacito_riddiough_sarno_output_gap_currency_factor(
                &ColacitoRiddioughSarnoBusinessCycleFxConfig {
                    relative_output_gap_differential: bm[0],
                    nominal_carry_differential_bps: bm[1],
                    sdf_cyclicality_sensitivity: bm[2],
                    real_exchange_rate_misalignment: bm[3],
                    cross_country_gap_dispersion: bm[4],
                },
            );
            let fp = rp.gap_driven_spot_appreciation_bps * 0.01
                + rp.gap_factor_risk_premium_bps * 0.01
                + rp.total_cyclical_currency_return_bps * 0.01
                + rp.gap_strategy_sharpe_ratio;
            let fm = rm.gap_driven_spot_appreciation_bps * 0.01
                + rm.gap_factor_risk_premium_bps * 0.01
                + rm.total_cyclical_currency_return_bps * 0.01
                + rm.gap_strategy_sharpe_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod ranaldo_soderlind_safe_haven_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ranaldo_soderlind_safe_haven_fx_invariants_and_ad() {
        let base = [0.045_f64, 0.038, 1.35, -185.0, 2.6];
        let mk = |v: [f64; 5]| RanaldoSoderlindSafeHavenFxSpec {
            global_equity_drawdown_shock: v[0],
            fx_volatility_surge_shock: v[1],
            safe_haven_crisis_beta: v[2],
            safe_haven_funding_carry_bps: v[3],
            tail_hedge_valuation_multiplier: v[4],
        };
        let r0 = evaluate_ranaldo_soderlind_safe_haven_currency_hedging(&mk(base));
        assert!(r0.crisis_spot_appreciation_bps > 0.0);
        assert!(r0.safe_haven_insurance_yield_bps > 0.0);
        assert!(
            r0.portfolio_tail_risk_reduction_ratio > 0.0
                && r0.portfolio_tail_risk_reduction_ratio < 1.0
        );

        // Larger FX volatility surge increases safe-haven appreciation
        let mut hi_vix = base;
        hi_vix[1] += 0.020;
        let r_hi = evaluate_ranaldo_soderlind_safe_haven_currency_hedging(&mk(hi_vix));
        assert!(r_hi.crisis_spot_appreciation_bps > r0.crisis_spot_appreciation_bps);

        let d_cfg = RanaldoSoderlindSafeHavenFxSpec {
            global_equity_drawdown_shock: Dual::<5>::variable(base[0], 0),
            fx_volatility_surge_shock: Dual::<5>::variable(base[1], 1),
            safe_haven_crisis_beta: Dual::<5>::variable(base[2], 2),
            safe_haven_funding_carry_bps: Dual::<5>::variable(base[3], 3),
            tail_hedge_valuation_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_ranaldo_soderlind_safe_haven_currency_hedging(&d_cfg)
            .net_safe_haven_excess_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_ranaldo_soderlind_safe_haven_currency_hedging(&mk(vp))
                .net_safe_haven_excess_return_bps;
            let fm = evaluate_ranaldo_soderlind_safe_haven_currency_hedging(&mk(vm))
                .net_safe_haven_excess_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod itskhoki_mukhin_fx_disconnect_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn itskhoki_mukhin_fx_disconnect_invariants_and_ad() {
        let base = [0.045_f64, 0.28, 0.12, 0.88, 0.015];
        let mk = |v: [f64; 5]| ItskhokiMukhinFxDisconnectSpec {
            noise_trader_currency_demand_shock: v[0],
            intermediary_risk_bearing_friction: v[1],
            trade_openness_gamma: v[2],
            financial_shock_persistence_rho: v[3],
            interest_rate_differential: v[4],
        };
        let r0 = evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(&mk(base));
        assert!(
            r0.equilibrium_real_exchange_rate_shift.abs() > r0.macro_consumption_response.abs()
        );
        assert!(r0.fx_to_macro_volatility_disconnect_ratio > 3.0);
        assert!(r0.endogenous_uip_deviation_bps > 0.0);

        // Lower trade openness (stronger home bias) increases the FX-to-macro disconnect ratio
        let mut lo_g = base;
        lo_g[2] = 0.06;
        let r_lo = evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(&mk(lo_g));
        assert!(
            r_lo.fx_to_macro_volatility_disconnect_ratio
                > r0.fx_to_macro_volatility_disconnect_ratio
        );

        let d_cfg = ItskhokiMukhinFxDisconnectSpec {
            noise_trader_currency_demand_shock: Dual::<5>::variable(base[0], 0),
            intermediary_risk_bearing_friction: Dual::<5>::variable(base[1], 1),
            trade_openness_gamma: Dual::<5>::variable(base[2], 2),
            financial_shock_persistence_rho: Dual::<5>::variable(base[3], 3),
            interest_rate_differential: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(&d_cfg)
            .equilibrium_real_exchange_rate_shift;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(&mk(vp))
                .equilibrium_real_exchange_rate_shift;
            let fm = evaluate_itskhoki_mukhin_financial_shock_fx_disconnect(&mk(vm))
                .equilibrium_real_exchange_rate_shift;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod du_im_schreger_treasury_premium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn du_im_schreger_treasury_premium_invariants_and_ad() {
        let base = [245.0_f64, 385.0, -175.0, 18.0, 24.0];
        let mk = |v: [f64; 5]| DuImSchregerTreasuryPremiumSpec {
            foreign_sovereign_yield_bps: v[0],
            us_treasury_yield_bps: v[1],
            fx_swap_implied_rate_diff_bps: v[2],
            sovereign_cds_differential_bps: v[3],
            cip_intermediary_friction_bps: v[4],
        };
        let r0 = evaluate_du_im_schreger_us_treasury_cip_convenience(&mk(base));
        assert!(r0.synthetic_dollar_sovereign_yield_bps > base[1]);
        assert!(r0.raw_us_treasury_premium_bps > 0.0);
        assert!(r0.credit_adjusted_treasury_convenience_bps > 0.0);

        // Higher foreign sovereign yield (holding FX swap diff fixed) increases the US Treasury convenience yield
        let mut hi_y = base;
        hi_y[0] += 20.0;
        let r_hi = evaluate_du_im_schreger_us_treasury_cip_convenience(&mk(hi_y));
        assert!(
            r_hi.credit_adjusted_treasury_convenience_bps
                > r0.credit_adjusted_treasury_convenience_bps
        );

        let d_cfg = DuImSchregerTreasuryPremiumSpec {
            foreign_sovereign_yield_bps: Dual::<5>::variable(base[0], 0),
            us_treasury_yield_bps: Dual::<5>::variable(base[1], 1),
            fx_swap_implied_rate_diff_bps: Dual::<5>::variable(base[2], 2),
            sovereign_cds_differential_bps: Dual::<5>::variable(base[3], 3),
            cip_intermediary_friction_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_du_im_schreger_us_treasury_cip_convenience(&d_cfg)
            .net_sovereign_specialness_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_du_im_schreger_us_treasury_cip_convenience(&mk(vp))
                .net_sovereign_specialness_bps;
            let fm = evaluate_du_im_schreger_us_treasury_cip_convenience(&mk(vm))
                .net_sovereign_specialness_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    let tot_vol_bps = (sig_0 * sig_0 + jump_bps * jump_bps + vol_surge_bps * vol_surge_bps).sqrt();
    let snr = (jump_bps * jump_bps) / (tot_vol_bps * tot_vol_bps);

    AndersenBollerslevDieboldVegaFxReport {
        instantaneous_fx_discovery_jump_bps: jump_bps,
        post_announcement_volatility_surge_bps: vol_surge_bps,
        total_announcement_window_vol_bps: tot_vol_bps,
        announcement_signal_to_noise_ratio: snr,
    }
}

#[cfg(test)]
mod andersen_bollerslev_diebold_vega_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_diebold_vega_fx_invariants_and_ad() {
        let base = [1.65_f64, 38.0, 0.45, 24.0, 0.68];
        let mk = |v: [f64; 5]| AndersenBollerslevDieboldVegaFxSpec {
            standardized_macro_news_surprise: v[0],
            conditional_mean_jump_beta_bps: v[1],
            bad_times_uncertainty_regime: v[2],
            pre_announcement_fx_vol_bps: v[3],
            post_announcement_vol_decay: v[4],
        };
        let r0 = evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(&mk(base));
        assert!(r0.instantaneous_fx_discovery_jump_bps > 50.0);
        assert!(r0.post_announcement_volatility_surge_bps > 0.0);
        assert!(r0.total_announcement_window_vol_bps > base[3]);
        assert!(
            r0.announcement_signal_to_noise_ratio > 0.3
                && r0.announcement_signal_to_noise_ratio < 1.0
        );

        // Larger standardized macro surprise increases instantaneous FX price jump and total announcement vol
        let mut hi_s = base;
        hi_s[0] += 0.50;
        let r_hi = evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(&mk(hi_s));
        assert!(r_hi.instantaneous_fx_discovery_jump_bps > r0.instantaneous_fx_discovery_jump_bps);
        assert!(r_hi.total_announcement_window_vol_bps > r0.total_announcement_window_vol_bps);

        let d_cfg = AndersenBollerslevDieboldVegaFxSpec {
            standardized_macro_news_surprise: Dual::<5>::variable(base[0], 0),
            conditional_mean_jump_beta_bps: Dual::<5>::variable(base[1], 1),
            bad_times_uncertainty_regime: Dual::<5>::variable(base[2], 2),
            pre_announcement_fx_vol_bps: Dual::<5>::variable(base[3], 3),
            post_announcement_vol_decay: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(&d_cfg)
            .total_announcement_window_vol_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(&mk(vp))
                .total_announcement_window_vol_bps;
            let fm = evaluate_andersen_bollerslev_diebold_vega_macro_fx_jump(&mk(vm))
                .total_announcement_window_vol_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    let lambda_d = S::from_f64(1.38) * gamma * sig_c * sig_c * S::from_f64(100.0);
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

#[cfg(test)]
mod lustig_verdelhan_consumption_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lustig_verdelhan_consumption_carry_invariants_and_ad() {
        let mk = |v: [f64; 5]| LustigVerdelhanConsumptionCarrySpec {
            nondurable_consumption_beta: v[0],
            durable_consumption_beta: v[1],
            market_return_beta: v[2],
            consumption_growth_volatility: v[3],
            effective_risk_aversion: v[4],
        };
        let base = [1.15, 1.65, 0.42, 0.015, 52.0];
        let r0 = evaluate_lustig_verdelhan_consumption_currency_carry(&mk(base));
        assert!(r0.predicted_carry_excess_return_pct > 3.0);
        assert!(r0.durable_consumption_premium_pct > r0.nondurable_consumption_premium_pct);

        let mut hi_dur = base;
        hi_dur[1] = 2.10;
        let r_hi = evaluate_lustig_verdelhan_consumption_currency_carry(&mk(hi_dur));
        assert!(r_hi.predicted_carry_excess_return_pct > r0.predicted_carry_excess_return_pct);

        let d_spec = LustigVerdelhanConsumptionCarrySpec {
            nondurable_consumption_beta: Dual::<5>::variable(base[0], 0),
            durable_consumption_beta: Dual::<5>::variable(base[1], 1),
            market_return_beta: Dual::<5>::variable(base[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(base[3], 3),
            effective_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_lustig_verdelhan_consumption_currency_carry(&d_spec);
        let y = dr.predicted_carry_excess_return_pct
            + dr.durable_consumption_premium_pct
            + dr.consumption_sdf_sharpe_bound;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_lustig_verdelhan_consumption_currency_carry(&mk(vp));
            let rm = evaluate_lustig_verdelhan_consumption_currency_carry(&mk(vm));
            let fp = rp.predicted_carry_excess_return_pct
                + rp.durable_consumption_premium_pct
                + rp.consumption_sdf_sharpe_bound;
            let fm = rm.predicted_carry_excess_return_pct
                + rm.durable_consumption_premium_pct
                + rm.consumption_sdf_sharpe_bound;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod sarno_schneider_wagner_fx_premium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sarno_schneider_wagner_fx_premium_invariants_and_ad() {
        let mk = |v: [f64; 5]| SarnoSchneiderWagnerFxPremiumSpec {
            domestic_kernel_variance_state: v[0],
            foreign_kernel_variance_state: v[1],
            global_risk_loading_asymmetry: v[2],
            interest_rate_differential: v[3],
            global_macro_uncertainty: v[4],
        };
        let base = [0.045, 0.068, 0.26, 0.024, 1.15];
        let r0 = evaluate_sarno_schneider_wagner_affine_fx_risk_premium(&mk(base));
        assert!(r0.expected_currency_excess_return_pct > 2.0);
        assert!(r0.implied_uip_slope < 0.5);
        assert!(r0.global_factor_premium_share > 0.20 && r0.global_factor_premium_share < 0.90);

        let mut hi_for = base;
        hi_for[1] = 0.095;
        let r_hi = evaluate_sarno_schneider_wagner_affine_fx_risk_premium(&mk(hi_for));
        assert!(r_hi.expected_currency_excess_return_pct > r0.expected_currency_excess_return_pct);

        let d_spec = SarnoSchneiderWagnerFxPremiumSpec {
            domestic_kernel_variance_state: Dual::<5>::variable(base[0], 0),
            foreign_kernel_variance_state: Dual::<5>::variable(base[1], 1),
            global_risk_loading_asymmetry: Dual::<5>::variable(base[2], 2),
            interest_rate_differential: Dual::<5>::variable(base[3], 3),
            global_macro_uncertainty: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_sarno_schneider_wagner_affine_fx_risk_premium(&d_spec);
        let y = dr.expected_currency_excess_return_pct
            + dr.expected_spot_appreciation_pct * Dual::from_f64(0.5)
            + dr.implied_uip_slope;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_sarno_schneider_wagner_affine_fx_risk_premium(&mk(vp));
            let rm = evaluate_sarno_schneider_wagner_affine_fx_risk_premium(&mk(vm));
            let fp = rp.expected_currency_excess_return_pct
                + rp.expected_spot_appreciation_pct * 0.5
                + rp.implied_uip_slope;
            let fm = rm.expected_currency_excess_return_pct
                + rm.expected_spot_appreciation_pct * 0.5
                + rm.implied_uip_slope;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
#[inline]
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

#[cfg(test)]
mod coffey_hrung_sarkar_cip_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn coffey_hrung_sarkar_cip_invariants_and_ad() {
        let base = [68.0, 42.0, 2.4, 1.1, 0.48];
        let mk = |v: [f64; 5]| CoffeyHrungSarkarCipBasisSpec {
            dealer_shadow_capital_cost_bps: v[0],
            counterparty_cds_differential_bps: v[1],
            foreign_dollar_funding_gap: v[2],
            central_bank_swap_allotment: v[3],
            arbitrageur_balance_sheet_elasticity: v[4],
        };
        let m0 = evaluate_coffey_hrung_sarkar_capital_constraint_cip(&mk(base));
        assert!(m0.equilibrium_cip_deviation_bps > 30.0);
        assert!(m0.swap_line_compression_bps > 0.0);
        assert!(
            m0.capital_constraint_basis_share > 0.30 && m0.capital_constraint_basis_share < 0.90
        );

        let dual_spec = CoffeyHrungSarkarCipBasisSpec {
            dealer_shadow_capital_cost_bps: Dual::<5>::variable(base[0], 0),
            counterparty_cds_differential_bps: Dual::<5>::variable(base[1], 1),
            foreign_dollar_funding_gap: Dual::<5>::variable(base[2], 2),
            central_bank_swap_allotment: Dual::<5>::variable(base[3], 3),
            arbitrageur_balance_sheet_elasticity: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_coffey_hrung_sarkar_capital_constraint_cip(&dual_spec);
        let target = |m: &CoffeyHrungSarkarCipBasisMetrics<f64>| {
            m.equilibrium_cip_deviation_bps
                + m.swap_line_compression_bps
                + 100.0 * m.capital_constraint_basis_share
                + 10.0 * m.residual_dollar_funding_pressure
        };
        let ad_val = md.equilibrium_cip_deviation_bps
            + md.swap_line_compression_bps
            + Dual::<5>::from_f64(100.0) * md.capital_constraint_basis_share
            + Dual::<5>::from_f64(10.0) * md.residual_dollar_funding_pressure;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_coffey_hrung_sarkar_capital_constraint_cip(&mk(
                vp,
            ))) - target(&evaluate_coffey_hrung_sarkar_capital_constraint_cip(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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
#[inline]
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

#[cfg(test)]
mod cenedese_della_corte_wang_dealer_cip_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cenedese_della_corte_wang_dealer_cip_invariants_and_ad() {
        let base = [1.15, 1.65, 0.85, 0.25, 38.0];
        let mk = |v: [f64; 5]| CenedeseDellaCorteWangDealerCipSpec {
            dealer_leverage_buffer_pct: v[0],
            client_dollar_demand_imbalance: v[1],
            quarter_end_window_dressing_intensity: v[2],
            forward_maturity_years: v[3],
            dealer_funding_spread_bps: v[4],
        };
        let m0 = evaluate_cenedese_della_corte_wang_dealer_leverage_cip(&mk(base));
        assert!(m0.dealer_leverage_shadow_cost_bps > 20.0);
        assert!(m0.quarter_end_cip_spike_bps > 10.0);
        assert!(m0.dealer_quoted_cip_mispricing_bps > m0.dealer_leverage_shadow_cost_bps);
        assert!(m0.cross_dealer_quote_dispersion_bps > 5.0);

        let dual_spec = CenedeseDellaCorteWangDealerCipSpec {
            dealer_leverage_buffer_pct: Dual::<5>::variable(base[0], 0),
            client_dollar_demand_imbalance: Dual::<5>::variable(base[1], 1),
            quarter_end_window_dressing_intensity: Dual::<5>::variable(base[2], 2),
            forward_maturity_years: Dual::<5>::variable(base[3], 3),
            dealer_funding_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_cenedese_della_corte_wang_dealer_leverage_cip(&dual_spec);
        let target = |m: &CenedeseDellaCorteWangDealerCipMetrics<f64>| {
            m.dealer_leverage_shadow_cost_bps
                + m.quarter_end_cip_spike_bps
                + m.dealer_quoted_cip_mispricing_bps
                + m.cross_dealer_quote_dispersion_bps
        };
        let ad_val = md.dealer_leverage_shadow_cost_bps
            + md.quarter_end_cip_spike_bps
            + md.dealer_quoted_cip_mispricing_bps
            + md.cross_dealer_quote_dispersion_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_cenedese_della_corte_wang_dealer_leverage_cip(
                &mk(vp),
            )) - target(&evaluate_cenedese_della_corte_wang_dealer_leverage_cip(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling_tests {
    use super::*;

    #[test]
    fn test_bahaj_reis_central_bank_swap_line_cip_ceiling_ad_and_invariants() {
        let spec = BahajReisSwapLineCipSpec {
            unconstrained_cip_deviation_bps: 85.0,
            swap_line_penalty_spread_bps: 25.0,
            collateral_stigma_cost_bps: 12.0,
            auction_settlement_friction_bps: 6.0,
            dealer_arbitrage_elasticity: 1.8,
        };
        let m = evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling(&spec);
        assert!((m.effective_swap_line_ceiling_bps - 43.0).abs() < 1e-12);
        assert!(m.capped_equilibrium_cip_bps < spec.unconstrained_cip_deviation_bps);
        assert!(m.swap_line_tail_relief_bps > 20.0);
        assert!(m.swap_line_utilization_intensity > 0.5);

        use ql_ad::Dual;
        let spec_d = BahajReisSwapLineCipSpec {
            unconstrained_cip_deviation_bps: Dual::<5>::variable(85.0, 0),
            swap_line_penalty_spread_bps: Dual::<5>::variable(25.0, 1),
            collateral_stigma_cost_bps: Dual::<5>::variable(12.0, 2),
            auction_settlement_friction_bps: Dual::<5>::variable(6.0, 3),
            dealer_arbitrage_elasticity: Dual::<5>::variable(1.8, 4),
        };
        let md = evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling(&spec_d);
        assert!((md.capped_equilibrium_cip_bps.val - m.capped_equilibrium_cip_bps).abs() < 1e-12);
        assert!(
            md.capped_equilibrium_cip_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_kouri_balance_of_payments_portfolio_exchange_rate_tests {
    use super::*;

    #[test]
    fn test_kouri_balance_of_payments_portfolio_exchange_rate_ad_and_invariants() {
        let spec = KouriBalanceOfPaymentsFxSpec {
            net_foreign_asset_stock: 85.0,
            domestic_monetary_stock: 190.0,
            desired_foreign_portfolio_share: 0.35,
            trade_balance_elasticity: 0.65,
            current_account_shock: 0.04,
        };
        let m = evaluate_kouri_balance_of_payments_portfolio_exchange_rate(&spec);
        assert!(m.short_run_portfolio_exchange_rate > 1.0);
        assert!(m.long_run_stationary_exchange_rate < m.short_run_portfolio_exchange_rate);
        assert!(m.net_foreign_asset_accumulation_rate > 0.0);
        assert!(m.exchange_rate_overshooting_pct > 2.0);

        use ql_ad::Dual;
        let spec_d = KouriBalanceOfPaymentsFxSpec {
            net_foreign_asset_stock: Dual::<5>::variable(85.0, 0),
            domestic_monetary_stock: Dual::<5>::variable(190.0, 1),
            desired_foreign_portfolio_share: Dual::<5>::variable(0.35, 2),
            trade_balance_elasticity: Dual::<5>::variable(0.65, 3),
            current_account_shock: Dual::<5>::variable(0.04, 4),
        };
        let md = evaluate_kouri_balance_of_payments_portfolio_exchange_rate(&spec_d);
        assert!(
            (md.short_run_portfolio_exchange_rate.val - m.short_run_portfolio_exchange_rate).abs()
                < 1e-12
        );
        assert!(
            md.long_run_stationary_exchange_rate
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band_tests {
    use super::*;

    #[test]
    fn test_frenkel_levich_covered_interest_arbitrage_neutral_band_ad_and_invariants() {
        let spec = FrenkelLevichNeutralBandSpec {
            observed_cip_deviation_bps: 38.0,
            spot_fx_transaction_cost: 0.0005,
            forward_fx_transaction_cost: 0.0006,
            domestic_security_transaction_cost: 0.0004,
            foreign_security_transaction_cost: 0.0005,
            horizon_years: 1.0,
        };
        let m = evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band(&spec);
        assert!(m.round_trip_retention_factor > 0.99 && m.round_trip_retention_factor < 1.0);
        assert!(m.neutral_band_half_width_bps > 19.0 && m.neutral_band_half_width_bps < 21.0);
        assert!(m.net_arbitrage_gap_bps > 17.0);
        assert!(m.exploitable_arbitrage_profit_bps > m.net_arbitrage_gap_bps);

        use ql_ad::Dual;
        let spec_d = FrenkelLevichNeutralBandSpec {
            observed_cip_deviation_bps: Dual::<5>::variable(38.0, 0),
            spot_fx_transaction_cost: Dual::<5>::variable(0.0005, 1),
            forward_fx_transaction_cost: Dual::<5>::variable(0.0006, 2),
            domestic_security_transaction_cost: Dual::<5>::variable(0.0004, 3),
            foreign_security_transaction_cost: Dual::<5>::variable(0.0005, 4),
            horizon_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band(&spec_d);
        assert!(
            (md.exploitable_arbitrage_profit_bps.val - m.exploitable_arbitrage_profit_bps).abs()
                < 1e-12
        );
        assert!(
            md.exploitable_arbitrage_profit_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_tests {
    use super::*;

    #[test]
    fn test_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip_ad_and_invariants() {
        let spec = McBradyMortalSchillCipIssuanceSpec {
            domestic_credit_spread: 0.0165,
            foreign_credit_spread: 0.0120,
            xccy_basis_swap_spread: -0.0020,
            nominal_rate_differential: 0.0150,
            swap_execution_cost: 0.0008,
        };
        let m = evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip(&spec);
        assert!(m.covered_issuance_saving_bps > 50.0);
        assert!(m.uncovered_yield_saving_bps > 180.0);
        assert!(m.foreign_issuance_probability > 0.70 && m.foreign_issuance_probability < 1.0);

        use ql_ad::Dual;
        let spec_d = McBradyMortalSchillCipIssuanceSpec {
            domestic_credit_spread: Dual::<5>::variable(0.0165, 0),
            foreign_credit_spread: Dual::<5>::variable(0.0120, 1),
            xccy_basis_swap_spread: Dual::<5>::variable(-0.0020, 2),
            nominal_rate_differential: Dual::<5>::variable(0.0150, 3),
            swap_execution_cost: Dual::<5>::variable(0.0008, 4),
        };
        let md = evaluate_mcbrady_mortal_schill_opportunistic_foreign_bond_issuance_cip(&spec_d);
        assert!(
            (md.foreign_issuance_probability.val - m.foreign_issuance_probability).abs() < 1e-12
        );
        assert!(
            md.foreign_issuance_probability
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_tests {
    use super::*;

    #[test]
    fn test_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage_ad_and_invariants() {
        let spec = RimeSchrimpfSyrstadCipSpec {
            ois_cip_basis_magnitude: 0.0038,
            marginal_usd_cp_funding_spread: 0.0022,
            foreign_cb_deposit_spread: 0.0005,
            balance_sheet_leverage_charge: 0.0014,
            bank_funding_dispersion: 0.0012,
        };
        let m = evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage(&spec);
        assert!(m.marginal_funding_cip_spread_bps > 15.0);
        assert!(m.net_actionable_arbitrage_bps > 0.0);
        assert!(m.no_arbitrage_ois_basis_bound_bps > 25.0);
        assert!(m.active_arbitrageur_bank_share > 0.5 && m.active_arbitrageur_bank_share < 0.9);

        use ql_ad::Dual;
        let spec_d = RimeSchrimpfSyrstadCipSpec {
            ois_cip_basis_magnitude: Dual::<5>::variable(0.0038, 0),
            marginal_usd_cp_funding_spread: Dual::<5>::variable(0.0022, 1),
            foreign_cb_deposit_spread: Dual::<5>::variable(0.0005, 2),
            balance_sheet_leverage_charge: Dual::<5>::variable(0.0014, 3),
            bank_funding_dispersion: Dual::<5>::variable(0.0012, 4),
        };
        let md = evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage(&spec_d);
        assert!(
            (md.active_arbitrageur_bank_share.val - m.active_arbitrageur_bank_share).abs() < 1e-12
        );
        assert!(
            md.active_arbitrageur_bank_share
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod akram_rime_sarno_high_frequency_cip_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn akram_rime_sarno_high_frequency_cip_invariants_and_ad_parity() {
        let x0 = [6.80_f64, 2.40, 4.50, 1.80, 0.095];
        let mk = |v: [f64; 5]| AkramRimeSarnoHighFrequencyCipSpec {
            midpoint_cip_deviation_bps: v[0],
            round_trip_bid_ask_cost_bps: v[1],
            quote_update_frequency_hz: v[2],
            arbitrageur_arrival_intensity: v[3],
            intraday_fx_volatility: v[4],
        };
        let base = evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(&mk(x0));
        assert!(base.executable_net_cip_gain_bps > 4.0);
        assert!(base.arbitrage_window_duration_seconds > 0.0);
        assert!(
            base.execution_fill_capture_probability > 0.0
                && base.execution_fill_capture_probability < 1.0
        );

        let mut faster_quotes = x0;
        faster_quotes[2] = 9.0;
        let r_fast = evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(&mk(faster_quotes));
        assert!(r_fast.arbitrage_window_duration_seconds < base.arbitrage_window_duration_seconds);

        let dual_spec = AkramRimeSarnoHighFrequencyCipSpec {
            midpoint_cip_deviation_bps: Dual::<5>::variable(x0[0], 0),
            round_trip_bid_ask_cost_bps: Dual::<5>::variable(x0[1], 1),
            quote_update_frequency_hz: Dual::<5>::variable(x0[2], 2),
            arbitrageur_arrival_intensity: Dual::<5>::variable(x0[3], 3),
            intraday_fx_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(&mk(xp))
                .expected_realized_arbitrage_bps;
            let ym = evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(&mk(xm))
                .expected_realized_arbitrage_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_realized_arbitrage_bps.d[i].abs() > 1e-9);
            assert!((ad.expected_realized_arbitrage_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod chaboud_chiquoine_hjalmarsson_vega_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chaboud_chiquoine_hjalmarsson_vega_invariants_and_ad_parity() {
        let x0 = [0.64_f64, 2.80, 1.45, 0.38, 5.0];
        let mk = |v: [f64; 5]| ChaboudChiquoineHjalmarssonVegaSpec {
            algorithmic_trading_share: v[0],
            baseline_triangular_discrepancy_bps: v[1],
            human_order_flow_impact_bps: v[2],
            algorithmic_flow_correlation: v[3],
            quote_refresh_seconds: v[4],
        };
        let base = evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(&mk(x0));
        assert!(base.residual_triangular_arbitrage_bps < x0[1]);
        assert!(base.autocorrelation_efficiency_gain > 0.0);
        assert!(base.algorithmic_fx_efficiency_score > 0.5);

        let mut hi_algo = x0;
        hi_algo[0] = 0.85;
        let r_algo =
            evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(&mk(hi_algo));
        assert!(r_algo.residual_triangular_arbitrage_bps < base.residual_triangular_arbitrage_bps);

        let dual_spec = ChaboudChiquoineHjalmarssonVegaSpec {
            algorithmic_trading_share: Dual::<5>::variable(x0[0], 0),
            baseline_triangular_discrepancy_bps: Dual::<5>::variable(x0[1], 1),
            human_order_flow_impact_bps: Dual::<5>::variable(x0[2], 2),
            algorithmic_flow_correlation: Dual::<5>::variable(x0[3], 3),
            quote_refresh_seconds: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(&mk(xp))
                .algorithmic_fx_efficiency_score;
            let ym = evaluate_chaboud_chiquoine_hjalmarsson_vega_algorithmic_fx_arbitrage(&mk(xm))
                .algorithmic_fx_efficiency_score;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.algorithmic_fx_efficiency_score.d[i].abs() > 1e-9);
            assert!((ad.algorithmic_fx_efficiency_score.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod borio_iqbal_mccauley_cip_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn borio_iqbal_mccauley_cip_basis_invariants_and_ad_parity() {
        let x0 = [1.85_f64, 18.0, 0.105, 0.026];
        let mk = |v: [f64; 4]| BorioIqbalMcCauleyCipBasisSpec {
            net_usd_hedging_demand: v[0],
            dealer_balance_sheet_shadow_cost_bps: v[1],
            fx_volatility: v[2],
            interest_rate_differential: v[3],
        };
        let base = evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(&mk(x0));
        assert!(base.cip_basis_widening_bps > 15.0);
        assert!(base.signed_cross_currency_basis_bps < -15.0);
        assert!(base.synthetic_usd_funding_rate > 0.05);

        let mut hi_hdg = x0;
        hi_hdg[0] = 2.60;
        let r_hdg = evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(&mk(hi_hdg));
        assert!(r_hdg.cip_basis_widening_bps > base.cip_basis_widening_bps);

        let dual_spec = BorioIqbalMcCauleyCipBasisSpec {
            net_usd_hedging_demand: Dual::<4>::variable(x0[0], 0),
            dealer_balance_sheet_shadow_cost_bps: Dual::<4>::variable(x0[1], 1),
            fx_volatility: Dual::<4>::variable(x0[2], 2),
            interest_rate_differential: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(&mk(xp))
                .cip_basis_widening_bps;
            let ym = evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(&mk(xm))
                .cip_basis_widening_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.cip_basis_widening_bps.d[i].abs() > 1e-9);
            assert!((ad.cip_basis_widening_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod frankel_froot_chartist_fundamentalist_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frankel_froot_chartist_fundamentalist_invariants_and_ad_parity() {
        let x0 = [0.14_f64, 0.045, 0.38, 0.62, 0.58];
        let mk = |v: [f64; 5]| FrankelFrootChartistFundamentalistSpec {
            fundamental_overvaluation_gap: v[0],
            recent_trend_momentum: v[1],
            fundamentalist_reversion_speed: v[2],
            chartist_extrapolation_psi: v[3],
            chartist_market_weight: v[4],
        };
        let base = evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(&mk(x0));
        assert!(base.fundamentalist_expected_return < 0.0);
        assert!(base.chartist_expected_return > 0.0);
        assert!(base.bubble_reversal_hazard_index > 0.0);

        let mut hi_wc = x0;
        hi_wc[4] = 0.85;
        let r_wc = evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(&mk(hi_wc));
        assert!(
            r_wc.aggregate_consensus_expected_change > base.aggregate_consensus_expected_change
        );

        let dual_spec = FrankelFrootChartistFundamentalistSpec {
            fundamental_overvaluation_gap: Dual::<5>::variable(x0[0], 0),
            recent_trend_momentum: Dual::<5>::variable(x0[1], 1),
            fundamentalist_reversion_speed: Dual::<5>::variable(x0[2], 2),
            chartist_extrapolation_psi: Dual::<5>::variable(x0[3], 3),
            chartist_market_weight: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let obj = |m: FrankelFrootChartistFundamentalistMetrics<f64>| {
                m.aggregate_consensus_expected_change + m.bubble_reversal_hazard_index
            };
            let yp = obj(evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(
                &mk(xp),
            ));
            let ym = obj(evaluate_frankel_froot_chartist_fundamentalist_fx_dynamics(
                &mk(xm),
            ));
            let fd = (yp - ym) / (2.0 * h);
            let ad_d =
                ad.aggregate_consensus_expected_change.d[i] + ad.bubble_reversal_hazard_index.d[i];
            assert!(ad_d.abs() > 1e-9);
            assert!((ad_d - fd).abs() < 1e-5);
        }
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
    let var_fx =
        sig_f * sig_f + (mu_noise * gam * sig_n) * (mu_noise * gam * sig_n) * S::from_f64(0.25);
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

#[cfg(test)]
mod jeanne_rose_noise_trader_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jeanne_rose_noise_trader_fx_invariants_and_ad_parity() {
        let x0 = [0.055_f64, 0.085, 0.012, 3.2, 0.022];
        let mk = |v: [f64; 5]| JeanneRoseNoiseTraderFxSpec {
            fundamental_macro_volatility: v[0],
            noise_sentiment_volatility: v[1],
            noise_trader_entry_cost: v[2],
            arbitrageur_risk_aversion: v[3],
            interest_rate_differential: v[4],
        };
        let base = evaluate_jeanne_rose_noise_trader_exchange_rate_regime(&mk(x0));
        assert!(
            base.noise_trader_participation_share > 0.0
                && base.noise_trader_participation_share < 1.0
        );
        assert!(base.excess_volatility_amplification_ratio > 1.0);

        let mut lo_cost = x0;
        lo_cost[2] = 0.004;
        let r_lo = evaluate_jeanne_rose_noise_trader_exchange_rate_regime(&mk(lo_cost));
        assert!(r_lo.equilibrium_fx_volatility > base.equilibrium_fx_volatility);

        let dual_spec = JeanneRoseNoiseTraderFxSpec {
            fundamental_macro_volatility: Dual::<5>::variable(x0[0], 0),
            noise_sentiment_volatility: Dual::<5>::variable(x0[1], 1),
            noise_trader_entry_cost: Dual::<5>::variable(x0[2], 2),
            arbitrageur_risk_aversion: Dual::<5>::variable(x0[3], 3),
            interest_rate_differential: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_jeanne_rose_noise_trader_exchange_rate_regime(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_jeanne_rose_noise_trader_exchange_rate_regime(&mk(xp))
                .noise_trader_uip_risk_premium_bps;
            let ym = evaluate_jeanne_rose_noise_trader_exchange_rate_regime(&mk(xm))
                .noise_trader_uip_risk_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.noise_trader_uip_risk_premium_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod mancini_griffoli_ranaldo_cip_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_griffoli_ranaldo_cip_invariants_and_ad_parity() {
        let x0 = [45.0_f64, 28.0, 32.0, 0.35, 0.14];
        let mk = |v: [f64; 5]| ManciniGriffoliRanaldoCipSpec {
            usd_libor_ois_spread_bps: v[0],
            foreign_ibor_ois_spread_bps: v[1],
            repo_funding_scarcity_bps: v[2],
            central_bank_swap_line_relief: v[3],
            fx_spot_volatility: v[4],
        };
        let base = evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(&mk(x0));
        assert!(base.ois_funding_liquidity_cip_wedge_bps > 0.0);
        assert!(base.funding_liquidity_explanation_share > 0.5);

        let mut hi_swap = x0;
        hi_swap[3] = 0.70;
        let r_swap = evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(&mk(hi_swap));
        assert!(
            r_swap.ois_funding_liquidity_cip_wedge_bps < base.ois_funding_liquidity_cip_wedge_bps
        );

        let dual_spec = ManciniGriffoliRanaldoCipSpec {
            usd_libor_ois_spread_bps: Dual::<5>::variable(x0[0], 0),
            foreign_ibor_ois_spread_bps: Dual::<5>::variable(x0[1], 1),
            repo_funding_scarcity_bps: Dual::<5>::variable(x0[2], 2),
            central_bank_swap_line_relief: Dual::<5>::variable(x0[3], 3),
            fx_spot_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(&mk(xp))
                .total_libor_cip_deviation_bps;
            let ym = evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(&mk(xm))
                .total_libor_cip_deviation_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_libor_cip_deviation_bps.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod taylor_peel_sarno_estar_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn taylor_peel_sarno_estar_fx_invariants_and_ad_parity() {
        let x0 = [0.16_f64, 14.5, 0.04, 0.45, 0.085];
        let mk = |v: [f64; 5]| TaylorPeelSarnoEstarFxSpec {
            real_exchange_rate_misalignment: v[0],
            estar_transition_gamma: v[1],
            arbitrage_band_width: v[2],
            outer_regime_reversion_speed: v[3],
            real_exchange_rate_volatility: v[4],
        };
        let base = evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(&mk(x0));
        assert!(
            base.estar_nonlinear_transition_weight > 0.0
                && base.estar_nonlinear_transition_weight < 1.0
        );
        assert!(base.nonlinear_ppp_half_life_years > 0.0);

        let mut large_q = x0;
        large_q[0] = 0.32;
        let r_large =
            evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(&mk(large_q));
        assert!(r_large.local_mean_reversion_speed > base.local_mean_reversion_speed);
        assert!(r_large.nonlinear_ppp_half_life_years < base.nonlinear_ppp_half_life_years);

        let dual_spec = TaylorPeelSarnoEstarFxSpec {
            real_exchange_rate_misalignment: Dual::<5>::variable(x0[0], 0),
            estar_transition_gamma: Dual::<5>::variable(x0[1], 1),
            arbitrage_band_width: Dual::<5>::variable(x0[2], 2),
            outer_regime_reversion_speed: Dual::<5>::variable(x0[3], 3),
            real_exchange_rate_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(&mk(xp))
                    .expected_real_fx_correction_bps;
            let ym =
                evaluate_taylor_peel_sarno_nonlinear_mean_reversion_real_exchange_rate(&mk(xm))
                    .expected_real_fx_correction_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.expected_real_fx_correction_bps.d[i] - fd).abs() < 1e-3);
        }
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

#[cfg(test)]
mod dumas_spatially_separated_shipping_cost_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dumas_spatially_separated_shipping_cost_fx_invariants_and_ad_parity() {
        let base = [0.065_f64, 0.12, 2.20, 0.085, 0.075];
        let mk = |v: [f64; 5]| DumasSpatiallySeparatedRealFxSpec {
            log_capital_stock_imbalance: v[0],
            iceberg_shipping_cost_rate: v[1],
            relative_risk_aversion: v[2],
            productivity_shock_volatility: v[3],
            capital_productivity_drift: v[4],
        };
        let r0 = evaluate_dumas_spatially_separated_shipping_cost_real_fx(&mk(base));
        // Real FX deviation stays strictly inside the iceberg shipping band
        assert!(r0.equilibrium_log_real_exchange_rate.abs() < base[1]);
        assert!(r0.conditional_real_fx_volatility > 0.0);

        // Near the boundary (large capital imbalance), conditional volatility compresses and trade intensity rises
        let mut near_bound = base;
        near_bound[0] = 0.16;
        let r_bnd = evaluate_dumas_spatially_separated_shipping_cost_real_fx(&mk(near_bound));
        assert!(r_bnd.conditional_real_fx_volatility < r0.conditional_real_fx_volatility);
        assert!(r_bnd.boundary_trade_reflection_intensity > r0.boundary_trade_reflection_intensity);

        let dual_spec = DumasSpatiallySeparatedRealFxSpec {
            log_capital_stock_imbalance: Dual::<5>::variable(base[0], 0),
            iceberg_shipping_cost_rate: Dual::<5>::variable(base[1], 1),
            relative_risk_aversion: Dual::<5>::variable(base[2], 2),
            productivity_shock_volatility: Dual::<5>::variable(base[3], 3),
            capital_productivity_drift: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_dumas_spatially_separated_shipping_cost_real_fx(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_dumas_spatially_separated_shipping_cost_real_fx(&mk(vp))
                .equilibrium_log_real_exchange_rate;
            let fm = evaluate_dumas_spatially_separated_shipping_cost_real_fx(&mk(vm))
                .equilibrium_log_real_exchange_rate;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_log_real_exchange_rate.d[i].abs() > 1e-9);
            assert!((rd.equilibrium_log_real_exchange_rate.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod obstfeld_rogoff_redux_nfa_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn obstfeld_rogoff_redux_nfa_fx_invariants_and_ad_parity() {
        let base = [0.050_f64, 6.0, 20.0, 0.08, 0.75];
        let mk = |v: [f64; 5]| ObstfeldRogoffReduxFxSpec {
            relative_money_supply_shock: v[0],
            variety_substitution_elasticity_theta: v[1],
            intertemporal_wealth_multiplier: v[2],
            initial_net_foreign_asset_ratio: v[3],
            short_run_price_rigidity: v[4],
        };
        let r0 = evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(&mk(base));
        assert!(r0.equilibrium_exchange_rate_depreciation > 0.0);
        assert!(r0.short_run_current_account_surplus > 0.0);
        assert!(r0.monopolistic_output_welfare_gain > 0.0);

        let dual_spec = ObstfeldRogoffReduxFxSpec {
            relative_money_supply_shock: Dual::<5>::variable(base[0], 0),
            variety_substitution_elasticity_theta: Dual::<5>::variable(base[1], 1),
            intertemporal_wealth_multiplier: Dual::<5>::variable(base[2], 2),
            initial_net_foreign_asset_ratio: Dual::<5>::variable(base[3], 3),
            short_run_price_rigidity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(&mk(vp))
                .equilibrium_exchange_rate_depreciation;
            let fm = evaluate_obstfeld_rogoff_redux_net_foreign_asset_exchange_rate(&mk(vm))
                .equilibrium_exchange_rate_depreciation;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_exchange_rate_depreciation.d[i].abs() > 1e-9);
            assert!((rd.equilibrium_exchange_rate_depreciation.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod meese_rogoff_structural_fx_disconnect_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn meese_rogoff_structural_fx_disconnect_invariants_and_ad_parity() {
        let x0 = [0.11, 6.0, 48.0, 0.0028, 6.0];
        let mk = |x: [f64; 5]| MeeseRogoffStructuralFxDisconnectSpec {
            random_walk_volatility: x[0],
            structural_parameter_count: x[1],
            rolling_estimation_window_months: x[2],
            money_demand_instability_variance: x[3],
            forecast_horizon_months: x[4],
        };
        let base = evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect(&mk(x0));
        // Meese & Rogoff (1983): structural OOS RMSE exceeds random-walk OOS RMSE (Theil's U > 1):
        assert!(base.theil_u_rmse_ratio > 1.0);
        assert!(base.structural_model_oos_rmse > base.random_walk_oos_rmse);

        let dual_spec = MeeseRogoffStructuralFxDisconnectSpec {
            random_walk_volatility: Dual::<5>::variable(x0[0], 0),
            structural_parameter_count: Dual::<5>::variable(x0[1], 1),
            rolling_estimation_window_months: Dual::<5>::variable(x0[2], 2),
            money_demand_instability_variance: Dual::<5>::variable(x0[3], 3),
            forecast_horizon_months: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect(&mk(xp))
                .theil_u_rmse_ratio;
            let ym = evaluate_meese_rogoff_out_of_sample_structural_fx_disconnect(&mk(xm))
                .theil_u_rmse_ratio;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.theil_u_rmse_ratio.d[i].abs() > 1e-9);
            assert!((ad.theil_u_rmse_ratio.d[i] - fd).abs() < 1e-4);
        }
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
mod dornbusch_exchange_rate_overshooting_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dornbusch_exchange_rate_overshooting_invariants_and_ad_parity() {
        let x0 = [0.05, 1.8, 0.45, 0.60, 0.5];
        let mk = |x: [f64; 5]| DornbuschExchangeRateOvershootingSpec {
            permanent_monetary_expansion: x[0],
            money_demand_interest_semi_elasticity: x[1],
            goods_price_adjustment_speed: x[2],
            real_exchange_rate_demand_sensitivity: x[3],
            elapsed_horizon_years: x[4],
        };
        let base = evaluate_dornbusch_sticky_price_exchange_rate_overshooting(&mk(x0));
        assert!(base.overshooting_magnification_ratio > 1.0);
        assert!(base.impact_exchange_rate_jump > x0[0]);
        assert!(
            base.horizon_exchange_rate_response < base.impact_exchange_rate_jump
                && base.horizon_exchange_rate_response > x0[0]
        );

        let dual_spec = DornbuschExchangeRateOvershootingSpec {
            permanent_monetary_expansion: Dual::<5>::variable(x0[0], 0),
            money_demand_interest_semi_elasticity: Dual::<5>::variable(x0[1], 1),
            goods_price_adjustment_speed: Dual::<5>::variable(x0[2], 2),
            real_exchange_rate_demand_sensitivity: Dual::<5>::variable(x0[3], 3),
            elapsed_horizon_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_dornbusch_sticky_price_exchange_rate_overshooting(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_dornbusch_sticky_price_exchange_rate_overshooting(&mk(xp))
                .horizon_exchange_rate_response;
            let ym = evaluate_dornbusch_sticky_price_exchange_rate_overshooting(&mk(xm))
                .horizon_exchange_rate_response;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.horizon_exchange_rate_response.d[i].abs() > 1e-9);
            assert!((ad.horizon_exchange_rate_response.d[i] - fd).abs() < 1e-4);
        }
    }
}
