use crate::NpvCube;
use ql_ad::Real;
use ql_curves::YieldTermStructure;

#[derive(Clone, Debug, PartialEq)]
pub struct AlbaneseCrepeyMporBalanceSheetSpec<T: Real = f64> {
    pub exposure_times: Vec<T>,
    pub clean_mtm_profile: Vec<T>,
    pub portfolio_vol_profile: Vec<T>,
    pub scheduled_cashflows_in_mpor: Vec<T>,
    pub mpor_years: T,
    pub csa_threshold: T,
    pub risk_free_rate: T,
    pub cpty_hazard_rate: T,
    pub cpty_lgd: T,
    pub bank_hazard_rate: T,
    pub bank_lgd: T,
    pub economic_capital_profile: Vec<T>,
    pub hurdle_rate: T,
    pub initial_margin_profile: Vec<T>,
    pub im_funding_spread: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AlbaneseCrepeyMporBalanceSheetReport<T: Real = f64> {
    pub classical_mpor_epe_profile: Vec<T>,
    pub sticky_mpor_epe_profile: Vec<T>,
    pub classical_mpor_cva: T,
    pub sticky_mpor_cva: T,
    pub mpor_coupon_spike_cva_amplification: T,
    pub unadjusted_fca_without_capital_offset: T,
    pub albanese_crepey_shareholder_fca: T,
    pub creditor_fda_wealth_transfer: T,
    pub mva: T,
    pub kva: T,
    pub shareholder_funds_transfer_price_ftp: T,
}
pub fn compute_albanese_crepey_mpor_and_balance_sheet_xva<T: Real>(
    s: &AlbaneseCrepeyMporBalanceSheetSpec<T>,
) -> AlbaneseCrepeyMporBalanceSheetReport<T> {
    let n = s.exposure_times.len();
    let mut cls = Vec::with_capacity(n);
    let mut sty = Vec::with_capacity(n);
    let smooth_pos = |x: T| T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-12)).sqrt());
    let sqrt_mpor = s.mpor_years.max_val(T::from_f64(1e-8)).sqrt();
    for i in 0..n {
        let sig = (s
            .portfolio_vol_profile
            .get(i)
            .copied()
            .unwrap_or(T::zero())
            .abs()
            * sqrt_mpor)
            .max_val(T::from_f64(1e-8));
        let mtm = s.clean_mtm_profile.get(i).copied().unwrap_or_else(T::zero);
        let mu_c = s.csa_threshold + T::from_f64(0.1) * (mtm - s.csa_threshold);
        let zc = mu_c / sig;
        let ec = mu_c * zc.norm_cdf() + sig * zc.norm_pdf();
        cls.push(ec);
        let cf = s
            .scheduled_cashflows_in_mpor
            .get(i)
            .copied()
            .unwrap_or_else(T::zero);
        let mu_s = mu_c + smooth_pos(cf);
        let zs = mu_s / sig;
        let es = mu_s * zs.norm_cdf() + sig * zs.norm_pdf();
        sty.push(es);
    }
    let mut cva = T::zero();
    let mut scva = T::zero();
    let mut fca_unadj = T::zero();
    let mut fca_sh = T::zero();
    let mut kva = T::zero();
    let mut mva = T::zero();
    let sf = s.bank_lgd * s.bank_hazard_rate;
    let sc = s.cpty_lgd * s.cpty_hazard_rate;
    let mut prev_t = T::zero();
    for i in 0..n {
        let ti = s.exposure_times[i];
        let dt = (ti - prev_t).max_val(T::from_f64(1e-6));
        prev_t = ti;
        let df = (-s.risk_free_rate * ti).exp() * dt;
        cva += sc * df * cls[i];
        scva += sc * df * sty[i];
        let cap = s
            .economic_capital_profile
            .get(i)
            .copied()
            .unwrap_or_else(T::zero);
        let im = s
            .initial_margin_profile
            .get(i)
            .copied()
            .unwrap_or_else(T::zero);
        fca_unadj += sf * df * sty[i];
        fca_sh += sf * df * smooth_pos(sty[i] - cap);
        kva += s.hurdle_rate * df * cap;
        mva += s.im_funding_spread * df * im;
    }
    let fda = (fca_unadj - fca_sh).max_val(T::zero());
    AlbaneseCrepeyMporBalanceSheetReport {
        classical_mpor_epe_profile: cls,
        sticky_mpor_epe_profile: sty,
        classical_mpor_cva: cva,
        sticky_mpor_cva: scva,
        mpor_coupon_spike_cva_amplification: scva / cva.max_val(T::from_f64(1e-12)) - T::one(),
        unadjusted_fca_without_capital_offset: fca_unadj,
        albanese_crepey_shareholder_fca: fca_sh,
        creditor_fda_wealth_transfer: fda,
        mva,
        kva,
        shareholder_funds_transfer_price_ftp: scva + fca_sh + mva + kva,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoPallaviciniCtdCollateralXvaSpec<T: Real = f64> {
    pub notional_mtm: T,
    pub maturity: T,
    pub num_steps: usize,
    pub base_ois_rate: T,
    pub csa_spread_ccy1: T,
    pub csa_spread_ccy2: T,
    pub csa_spread_ccy3: T,
    pub csa_mean_reversion: T,
    pub csa_vol_ccy1: T,
    pub csa_vol_ccy2: T,
    pub csa_vol_ccy3: T,
    pub csa_correlation: T,
    pub cpty_hazard_rate: T,
    pub cpty_lgd: T,
    pub own_hazard_rate: T,
    pub own_lgd: T,
    pub exposure_volatility: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrigoPallaviciniCtdCollateralXvaReport<T: Real = f64> {
    pub single_ccy1_discount_factor: T,
    pub intrinsic_max_csa_discount_factor: T,
    pub ctd_stochastic_csa_discount_factor: T,
    pub ctd_collateral_switch_option_value: T,
    pub effective_ctd_spread_pickup_bps: T,
    pub risk_free_closeout_bcva: T,
    pub replacement_cost_closeout_bcva: T,
    pub closeout_contagion_spread_impact: T,
}

fn ctd_mean_reversion_integral<T: Real>(a: T, t: T) -> T {
    // (1-exp(-2*a*t))/(2*a), with the exact zero-mean-reversion jet.
    let x = a.val() * t.val();
    if x.abs() < 1e-6 {
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        let t5 = t4 * t;
        t - a * t2 + a * a * t3 * (2.0 / 3.0) - a * a * a * t4 / 3.0
            + a * a * a * a * t5 * (2.0 / 15.0)
    } else {
        -(-a * (t * 2.0)).exp_m1() / (a * 2.0)
    }
}
fn clark_max2<T: Real>(mu1: T, v1_sq: T, mu2: T, v2_sq: T, rho12: T) -> (T, T, T) {
    let v1 = v1_sq.max_val(T::from_f64(1e-16)).sqrt();
    let v2 = v2_sq.max_val(T::from_f64(1e-16)).sqrt();
    let a_sq = (v1_sq + v2_sq - T::from_f64(2.0) * rho12 * v1 * v2).max_val(T::from_f64(1e-14));
    let a = a_sq.sqrt();
    let d = (mu1 - mu2) / a;
    let p1 = d.norm_cdf();
    let p2 = T::one() - p1;
    let pdf = d.norm_pdf();
    let mu = mu1 * p1 + mu2 * p2 + a * pdf;
    let second = (mu1 * mu1 + v1_sq) * p1 + (mu2 * mu2 + v2_sq) * p2 + (mu1 + mu2) * a * pdf;
    ((mu), (second - mu * mu).max_val(T::from_f64(1e-14)), p1)
}
pub fn compute_brigo_pallavicini_ctd_collateral_and_closeout_xva<T: Real>(
    s: &BrigoPallaviciniCtdCollateralXvaSpec<T>,
) -> BrigoPallaviciniCtdCollateralXvaReport<T> {
    let n = s.num_steps.max(1);
    let dt = s.maturity / T::from_f64(n as f64);
    let mut integ = T::zero();
    let maxs = s
        .csa_spread_ccy1
        .max_val(s.csa_spread_ccy2)
        .max_val(s.csa_spread_ccy3);
    if s.maturity.val() == 0.0 {
        let df = (-s.base_ois_rate * s.maturity).exp();
        let csa_df = (-(s.base_ois_rate + maxs) * s.maturity).exp();
        let bcva = (s.cpty_hazard_rate * s.cpty_lgd * s.notional_mtm.max_val(T::zero())
            - s.own_hazard_rate * s.own_lgd * (-s.notional_mtm).max_val(T::zero()))
            * s.maturity;
        return BrigoPallaviciniCtdCollateralXvaReport {
            single_ccy1_discount_factor: df,
            intrinsic_max_csa_discount_factor: csa_df,
            ctd_stochastic_csa_discount_factor: csa_df,
            ctd_collateral_switch_option_value: T::zero(),
            effective_ctd_spread_pickup_bps: T::zero(),
            risk_free_closeout_bcva: bcva,
            replacement_cost_closeout_bcva: bcva,
            closeout_contagion_spread_impact: T::zero(),
        };
    }
    let degenerate = s.csa_correlation.val() > 0.999
        && (s.csa_spread_ccy1 - s.csa_spread_ccy2).abs().val() < 1e-12
        && (s.csa_spread_ccy2 - s.csa_spread_ccy3).abs().val() < 1e-12
        && (s.csa_vol_ccy1 - s.csa_vol_ccy2).abs().val() < 1e-12
        && (s.csa_vol_ccy2 - s.csa_vol_ccy3).abs().val() < 1e-12;
    let v1_sq = s.csa_vol_ccy1 * s.csa_vol_ccy1;
    let v2_sq = s.csa_vol_ccy2 * s.csa_vol_ccy2;
    let v3_sq = s.csa_vol_ccy3 * s.csa_vol_ccy3;
    let mut mus = Vec::with_capacity(n);
    for k in 0..n {
        let t = T::from_f64(k as f64 + 0.5) * dt;
        if degenerate || s.maturity.val() == 0.0 {
            mus.push(maxs);
            integ += maxs * dt;
            continue;
        }
        let g = ctd_mean_reversion_integral(s.csa_mean_reversion, t);
        let v1 = v1_sq * g;
        let v2 = v2_sq * g;
        let v3 = v3_sq * g;
        let sqrt_g = g.sqrt();
        let (mu12, v12, p1) = clark_max2(
            s.csa_spread_ccy1,
            v1,
            s.csa_spread_ccy2,
            v2,
            s.csa_correlation,
        );
        let v12s = v12.max_val(T::from_f64(1e-16)).sqrt();
        let rho123_num =
            sqrt_g * s.csa_correlation * (s.csa_vol_ccy1 * p1 + s.csa_vol_ccy2 * (T::one() - p1));
        let rho123 = (rho123_num / v12s)
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999));
        let (mu123_raw, _, _) = clark_max2(mu12, v12, s.csa_spread_ccy3, v3, rho123);
        mus.push(mu123_raw);
        integ += mu123_raw * dt;
    }
    let d1 = (-s.base_ois_rate * s.maturity).exp();
    let intrinsic = d1 * (-maxs * s.maturity).exp();
    let stochastic = d1 * (-integ).exp();
    let ctd = (intrinsic - stochastic).max_val(T::zero());
    let pickup = (mus.iter().copied().fold(T::zero(), |a, x| a + x) / n as f64 - maxs) * 1e4;
    let mut cva = T::zero();
    let mut theta_next = T::zero();
    let mut theta = T::zero();
    let step_decay = (-(s.base_ois_rate + s.cpty_hazard_rate + s.own_hazard_rate) * dt).exp();
    for kk in (0..n).rev() {
        let t = T::from_f64(kk as f64 + 0.5) * dt;
        let mu123 = mus[kk];
        let disc_surv =
            (-(s.base_ois_rate + mu123 + s.cpty_hazard_rate + s.own_hazard_rate) * t).exp();
        let sig = (s.exposure_volatility * t.sqrt()).max_val(T::from_f64(1e-6));
        let m = s.notional_mtm;
        let z = m / sig;
        let ep = m * z.norm_cdf() + sig * z.norm_pdf();
        let en = ep - m;
        cva += disc_surv
            * (s.cpty_hazard_rate * s.cpty_lgd * ep - s.own_hazard_rate * s.own_lgd * en)
            * dt;
        let mut th = theta_next;
        for _ in 0..6 {
            let mm = s.notional_mtm - th;
            let zz = mm / sig;
            let epp = mm * zz.norm_cdf() + sig * zz.norm_pdf();
            let enn = epp - mm;
            th = theta_next * step_decay
                + (s.cpty_hazard_rate * s.cpty_lgd * epp - s.own_hazard_rate * s.own_lgd * enn)
                    * dt;
        }
        theta = th;
        theta_next = th;
    }
    let rep = theta;
    BrigoPallaviciniCtdCollateralXvaReport {
        single_ccy1_discount_factor: d1,
        intrinsic_max_csa_discount_factor: intrinsic,
        ctd_stochastic_csa_discount_factor: stochastic,
        ctd_collateral_switch_option_value: ctd,
        effective_ctd_spread_pickup_bps: pickup,
        risk_free_closeout_bcva: cva,
        replacement_cost_closeout_bcva: rep,
        closeout_contagion_spread_impact: (rep - cva).abs(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GregoryNettingSetAllocationSpec<T: Real = f64> {
    pub trade_weights: Vec<T>,
    pub trade_expected_mtms: Vec<T>,
    pub trade_exposure_vols: Vec<T>,
    pub correlation_matrix: Vec<Vec<T>>,
    pub collateral_fraction: T,
    pub horizon: f64,
    pub num_steps: usize,
    pub risk_free_rate: T,
    pub cpty_hazard_rate: T,
    pub cpty_lgd: T,
    pub own_hazard_rate: T,
    pub own_lgd: T,
    pub funding_spread: T,
    pub colva_spread: T,
}
#[derive(Clone, Debug, PartialEq)]
pub struct GregoryNettingSetAllocationReport<T: Real = f64> {
    pub netted_total_xva: T,
    pub standalone_total_xva: T,
    pub netting_benefit: T,
    pub netting_factor: T,
    pub euler_allocated_cva: Vec<T>,
    pub euler_allocated_dva: Vec<T>,
    pub euler_allocated_fva: Vec<T>,
    pub euler_allocated_total_xva: Vec<T>,
    pub incremental_xva_by_trade: Vec<T>,
}
pub fn allocate_gregory_netting_set_xva<T: Real>(
    s: &GregoryNettingSetAllocationSpec<T>,
) -> GregoryNettingSetAllocationReport<T> {
    let n = s
        .trade_weights
        .len()
        .min(s.trade_expected_mtms.len())
        .min(s.trade_exposure_vols.len());
    if n == 0 {
        return GregoryNettingSetAllocationReport {
            netted_total_xva: T::zero(),
            standalone_total_xva: T::zero(),
            netting_benefit: T::zero(),
            netting_factor: T::zero(),
            euler_allocated_cva: Vec::new(),
            euler_allocated_dva: Vec::new(),
            euler_allocated_fva: Vec::new(),
            euler_allocated_total_xva: Vec::new(),
            incremental_xva_by_trade: Vec::new(),
        };
    }
    let a = (T::one() - s.collateral_fraction).max_val(T::from_f64(1e-12));
    let mut mu = T::zero();
    for i in 0..n {
        mu += s.trade_weights[i] * s.trade_expected_mtms[i];
    }
    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fva = T::zero();
    let mut ac = vec![T::zero(); n];
    let mut ad = vec![T::zero(); n];
    let mut af = vec![T::zero(); n];
    let mut cross = vec![T::zero(); n];
    for i in 0..n {
        for j in 0..n {
            cross[i] += s.trade_weights[j]
                * s.correlation_matrix
                    .get(i)
                    .and_then(|r| r.get(j))
                    .copied()
                    .unwrap_or(T::zero())
                * s.trade_exposure_vols[i]
                * s.trade_exposure_vols[j];
        }
    }
    let var = (0..n)
        .fold(T::zero(), |acc, i| acc + s.trade_weights[i] * cross[i])
        .max_val(T::from_f64(1e-16));
    let base_sig = (a * a * var).max_val(T::from_f64(1e-14)).sqrt();
    let steps = s.num_steps.max(1);
    let step_factors: Vec<(T, T, T, T)> = (1..=steps)
        .map(|k| {
            let t = s.horizon * k as f64 / steps as f64;
            let sk = T::from_f64((t * (1.0 - 0.5 * t / s.horizon.max(1e-8))).max(0.0).sqrt());
            let wt = T::from_f64(s.horizon / steps as f64)
                * (-(s.risk_free_rate + s.cpty_hazard_rate + s.own_hazard_rate) * T::from_f64(t))
                    .exp();
            let wc = wt * s.cpty_hazard_rate * s.cpty_lgd;
            let wd = -wt * s.own_hazard_rate * s.own_lgd;
            let wf = wt * s.funding_spread + wt * s.colva_spread * s.collateral_fraction / a;
            (sk, wc, wd, wf)
        })
        .collect();
    for &(sk, wc, wd, wf) in &step_factors {
        let m = a * mu * sk;
        let sig = base_sig * sk;
        let d = m / sig.max_val(T::from_f64(1e-10));
        let cdf_pos = d.norm_cdf();
        let cdf_neg = T::one() - cdf_pos;
        let pdf_d = d.norm_pdf();
        let risk_factor = a * a * sk * sk * pdf_d / sig.max_val(T::from_f64(1e-10));
        let epe = m * cdf_pos + sig * pdf_d;
        let ene = -m * cdf_neg + sig * pdf_d;
        cva += wc * epe;
        dva += wd * ene;
        fva += wf * (epe + ene);
        for i in 0..n {
            let drift_term = s.trade_weights[i] * a * s.trade_expected_mtms[i] * sk;
            let risk = s.trade_weights[i] * cross[i] * risk_factor;
            let cva_i = drift_term * cdf_pos + risk;
            let dva_i = -drift_term * cdf_neg + risk;
            ac[i] += wc * cva_i;
            ad[i] += wd * dva_i;
            af[i] += wf * (cva_i + dva_i);
        }
    }
    let total = cva + dva + fva;
    let mut weights = vec![T::zero(); n];
    let mut stand = T::zero();
    for i in 0..n {
        if s.trade_weights[i].val() == 0.0 {
            stand += T::zero();
            continue;
        }
        let mu_i = s.trade_weights[i] * s.trade_expected_mtms[i];
        let corr_ii = s
            .correlation_matrix
            .get(i)
            .and_then(|row| row.get(i))
            .copied()
            .unwrap_or(T::zero());
        let var_i = (s.trade_weights[i]
            * s.trade_weights[i]
            * corr_ii
            * s.trade_exposure_vols[i]
            * s.trade_exposure_vols[i])
            .max_val(T::from_f64(1e-16));
        stand += allocate_gregory_netting_set_xva_from_moments(s, mu_i, var_i, &step_factors);
    }
    let alloc_total: Vec<T> = (0..n).map(|i| ac[i] + ad[i] + af[i]).collect();
    let mut inc = Vec::with_capacity(n);
    for i in 0..n {
        weights.copy_from_slice(&s.trade_weights[..n]);
        weights[i] = T::zero();
        let (mu_w, var_w) = gregory_moments(s, &weights);
        inc.push(
            total - allocate_gregory_netting_set_xva_from_moments(s, mu_w, var_w, &step_factors),
        );
    }
    GregoryNettingSetAllocationReport {
        netted_total_xva: total,
        standalone_total_xva: stand,
        netting_benefit: (stand - total).max_val(T::zero()),
        netting_factor: total / stand.max_val(T::from_f64(1e-12)),
        euler_allocated_cva: ac,
        euler_allocated_dva: ad,
        euler_allocated_fva: af,
        euler_allocated_total_xva: alloc_total,
        incremental_xva_by_trade: inc,
    }
}
fn gregory_moments<T: Real>(s: &GregoryNettingSetAllocationSpec<T>, weights: &[T]) -> (T, T) {
    let n = weights
        .len()
        .min(s.trade_expected_mtms.len())
        .min(s.trade_exposure_vols.len());
    let mut mu = T::zero();
    let mut var = T::zero();
    for i in 0..n {
        mu += weights[i] * s.trade_expected_mtms[i];
        for j in 0..n {
            var += weights[i]
                * weights[j]
                * s.correlation_matrix
                    .get(i)
                    .and_then(|row| row.get(j))
                    .copied()
                    .unwrap_or(T::zero())
                * s.trade_exposure_vols[i]
                * s.trade_exposure_vols[j];
        }
    }
    (mu, var)
}

fn allocate_gregory_netting_set_xva_from_moments<T: Real>(
    s: &GregoryNettingSetAllocationSpec<T>,
    mu: T,
    var: T,
    step_factors: &[(T, T, T, T)],
) -> T {
    let a = (T::one() - s.collateral_fraction).max_val(T::from_f64(1e-12));
    let base_sig = (a * a * var).sqrt();
    let mut x = T::zero();
    for &(sk, wc, wd, wf) in step_factors {
        let m = a * mu * sk;
        let sig = base_sig * sk;
        let d = m / sig.max_val(T::from_f64(1e-10));
        let pdf_d = d.norm_pdf();
        let cdf_pos = d.norm_cdf();
        let e = m * cdf_pos + sig * pdf_d;
        let en = -m * (T::one() - cdf_pos) + sig * pdf_d;
        x += wc * e + wd * en + wf * (e + en);
    }
    x
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CsaSpec {
    pub threshold_cpty: f64,
    pub threshold_self: f64,
    pub mta: f64,
}
impl CsaSpec {
    /// Remaining signed uncollateralized exposure for a netting set.
    ///
    /// Variation margin is called only when the positive/negative exposure
    /// exceeds the threshold plus the minimum transfer amount.  Once a call
    /// is made the residual is the threshold (not the collateral call itself).
    pub fn collateralized_exposure<T: Real>(&self, x: T) -> T {
        if x.val() >= 0.0 {
            collateralized_exposure(x, self.threshold_cpty, self.mta)
        } else {
            -collateralized_exposure(-x, self.threshold_self, self.mta)
        }
    }
}

/// Positive remaining exposure after a one-way CSA margin call.
///
/// The branch is selected using the primal value while all arithmetic in the
/// selected branch remains in `T`, preserving Dual/Dual2/TapeVar tangents.
/// For a zero-threshold, zero-MTA CSA this is identically zero for positive
/// mark-to-market values, as expected for continuous variation margin.
pub fn collateralized_exposure<T: Real>(mtm: T, threshold_cpty: f64, mta: f64) -> T {
    let e = mtm.max_val(T::zero());
    let threshold = T::from_f64(threshold_cpty.max(0.0));
    let excess = e - threshold;
    if excess.val() > mta.max(0.0) {
        e.min_val(threshold)
    } else {
        e
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct XvaReport<T: Real> {
    pub ee: Vec<T>,
    pub ene: Vec<T>,
    pub pfe_95: Vec<f64>,
    pub epe: T,
    pub cva: T,
    pub dva: T,
    pub fva: T,
}

/// Expected positive exposure by simulation time, aggregated across all
/// netting sets.  The result is intentionally `f64` for charting and report
/// consumers; the AD-preserving XVA valuation remains available through
/// `compute_xva`.
pub fn expected_positive_exposure<T: Real>(cube: &NpvCube<T>) -> Vec<f64> {
    let n_times = cube.times.len();
    let paths = cube.n_paths;
    let mut profile = Vec::with_capacity(n_times);
    let mut by_path = vec![0.0; paths];
    for k in 0..n_times {
        by_path.fill(0.0);
        for ns_block in cube.data.chunks_exact(n_times * paths) {
            let slice = &ns_block[k * paths..(k + 1) * paths];
            for (total, value) in by_path.iter_mut().zip(slice) {
                *total += value.val().max(0.0);
            }
        }
        let sum: f64 = by_path.iter().sum();
        profile.push(sum / paths.max(1) as f64);
    }
    profile
}

/// Empirical potential future exposure by simulation time.
pub fn potential_future_exposure<T: Real>(cube: &NpvCube<T>, quantile: f64) -> Vec<f64> {
    let q = quantile.clamp(0.0, 1.0);
    let n_times = cube.times.len();
    let paths = cube.n_paths;
    let mut values = Vec::with_capacity(paths);
    let mut profile = Vec::with_capacity(n_times);
    for k in 0..n_times {
        values.clear();
        values.resize(paths, 0.0);
        for ns_block in cube.data.chunks_exact(n_times * paths) {
            let slice = &ns_block[k * paths..(k + 1) * paths];
            for (total, value) in values.iter_mut().zip(slice) {
                *total += value.val().max(0.0);
            }
        }
        values.sort_by(f64::total_cmp);
        let index = (q * values.len().saturating_sub(1) as f64).round() as usize;
        profile.push(values.get(index).copied().unwrap_or(0.0));
    }
    profile
}

#[allow(clippy::too_many_arguments)]
pub fn compute_xva<T: Real>(
    cube: &NpvCube<T>,
    curve: &impl YieldTermStructure<T>,
    csa: Option<&CsaSpec>,
    hc: T,
    lc: T,
    hs: T,
    ls: T,
    fs: T,
) -> XvaReport<T> {
    let mut ee = Vec::with_capacity(cube.times.len());
    let mut ene = Vec::with_capacity(cube.times.len());
    let mut pfe = Vec::with_capacity(cube.times.len());
    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fva = T::zero();
    let mut pos_vals = Vec::with_capacity(cube.n_paths);
    let mut neg_vals = Vec::with_capacity(cube.n_paths);
    let mut raw = Vec::with_capacity(cube.n_paths);
    let mut sc0 = T::one();
    let mut sb0 = T::one();
    for k in 0..cube.times.len() {
        // Keep positive and negative exposures separate all the way through
        // aggregation.  Summing signed MTMs first would illegally net two
        // distinct legal netting sets (e.g. +10 and -8 -> +2 instead of +10).
        pos_vals.clear();
        neg_vals.clear();
        pos_vals.resize(cube.n_paths, T::zero());
        neg_vals.resize(cube.n_paths, T::zero());
        for ns_block in cube.data.chunks_exact(cube.times.len() * cube.n_paths) {
            let slice = &ns_block[k * cube.n_paths..(k + 1) * cube.n_paths];
            for ((pos, neg), &v) in pos_vals.iter_mut().zip(neg_vals.iter_mut()).zip(slice) {
                match csa {
                    Some(c) => {
                        *pos += collateralized_exposure(v, c.threshold_cpty, c.mta);
                        *neg -= collateralized_exposure(-v, c.threshold_self, c.mta);
                    }
                    None => {
                        *pos += v.max_val(T::zero());
                        *neg += v.min_val(T::zero());
                    }
                }
            }
        }
        let e = pos_vals.iter().copied().fold(T::zero(), |a, b| a + b)
            / T::from_f64(cube.n_paths.max(1) as f64);
        let n = neg_vals.iter().copied().fold(T::zero(), |a, b| a + b)
            / T::from_f64(cube.n_paths.max(1) as f64);
        raw.clear();
        raw.extend(pos_vals.iter().map(|x| x.val()));
        raw.sort_by(|a, b| a.total_cmp(b));
        let idx = ((0.95 * (raw.len().saturating_sub(1) as f64)).round() as usize)
            .min(raw.len().saturating_sub(1));
        ee.push(e);
        ene.push(n);
        pfe.push(raw.get(idx).copied().unwrap_or(0.));
        let prev = if k == 0 { 0. } else { cube.times[k - 1] };
        let t = cube.times[k];
        let df = curve.discount_factor(t);
        let sc = (-hc * t).exp();
        let sb = (-hs * t).exp();
        cva += lc * e * df * (sc0 - sc) * sb0;
        dva -= ls * n * df * (sb0 - sb) * sc0;
        fva += fs * (e + n) * df * sc * sb * T::from_f64(t - prev);
        sc0 = sc;
        sb0 = sb;
    }
    // EPE is a time integral, not an unweighted arithmetic mean.  Include
    // EE(0)=0 and use trapezoidal integration on the supplied irregular grid.
    let epe = if let Some(&t_last) = cube.times.last() {
        if t_last > 0.0 && ee.len() == cube.times.len() {
            let mut integral = T::zero();
            let mut prev_t = 0.0;
            let mut prev_ee = T::zero();
            for (&t, &e_t) in cube.times.iter().zip(&ee) {
                let dt = (t - prev_t).max(0.0);
                integral += (prev_ee + e_t) * (0.5 * dt);
                prev_t = t;
                prev_ee = e_t;
            }
            integral / T::from_f64(t_last)
        } else {
            T::zero()
        }
    } else {
        T::zero()
    };
    XvaReport {
        ee,
        ene,
        pfe_95: pfe,
        epe,
        cva,
        dva,
        fva,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_correlated_first_to_default_bilateral_xva<T: Real>(
    cube: &NpvCube<T>,
    curve: &impl YieldTermStructure<T>,
    csa: Option<&CsaSpec>,
    hc: T,
    lc: T,
    hs: T,
    ls: T,
    fs: T,
    rho_cb: T,
) -> XvaReport<T> {
    let mut ee = Vec::with_capacity(cube.times.len());
    let mut ene = Vec::with_capacity(cube.times.len());
    let mut pfe = Vec::with_capacity(cube.times.len());
    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fva = T::zero();
    let inv_paths = T::from_f64(1.0 / cube.n_paths.max(1) as f64);
    let mut vals = Vec::with_capacity(cube.n_paths);
    let rho_clamped = rho_cb
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));
    let inverse_survival = |t: T| {
        let z = T::from_f64(ql_math::inv_norm_cdf(t.val().clamp(1e-14, 1.0 - 1e-14)));
        let mut x = z;
        for _ in 0..2 {
            x -= (x.norm_cdf() - t) / x.norm_pdf().max_val(T::from_f64(1e-14));
        }
        x
    };
    let joint_from_normals = |xc: T, xb: T| ql_math::bivariate_normal_cdf(xc, xb, rho_clamped);
    let mut sc0 = T::one();
    let mut sb0 = T::one();
    let mut xc0: Option<T> = None;
    let mut xb0: Option<T> = None;
    let mut j00 = T::one();
    for k in 0..cube.times.len() {
        let t = cube.times[k];
        let prev = if k == 0 { 0.0 } else { cube.times[k - 1] };
        let dt = (t - prev).max(0.0);
        let mut pos = T::zero();
        let mut neg = T::zero();
        vals.clear();
        for p in 0..cube.n_paths {
            let mut ep = T::zero();
            let mut en = T::zero();
            for ns in 0..cube.n_netting_sets {
                let x = cube.time_slice(ns, k)[p];
                ep += if let Some(c) = csa {
                    collateralized_exposure(x, c.threshold_cpty, c.mta)
                } else {
                    x.max_val(T::zero())
                };
                en += if let Some(c) = csa {
                    -collateralized_exposure(-x, c.threshold_self, c.mta)
                } else {
                    x.min_val(T::zero())
                };
            }
            pos += ep;
            neg += en;
            vals.push(ep.val());
        }
        let ep = pos * inv_paths;
        let en = neg * inv_paths;
        vals.sort_by(f64::total_cmp);
        let ix = (0.95 * vals.len().saturating_sub(1) as f64).round() as usize;
        ee.push(ep);
        ene.push(en);
        pfe.push(vals.get(ix).copied().unwrap_or(0.0));
        let sc1 = (-hc * T::from_f64(t)).exp();
        let sb1 = (-hs * T::from_f64(t)).exp();
        let xc1 = (sc1.val() > 0.0 && sc1.val() < 1.0).then(|| inverse_survival(sc1));
        let xb1 = (sb1.val() > 0.0 && sb1.val() < 1.0).then(|| inverse_survival(sb1));
        let pair = |tc: T, tb: T, xc: Option<T>, xb: Option<T>| {
            if tc.val() <= 0.0 || tb.val() <= 0.0 {
                T::zero()
            } else if tc.val() >= 1.0 - 1e-14 {
                tb
            } else if tb.val() >= 1.0 - 1e-14 {
                tc
            } else {
                joint_from_normals(
                    xc.unwrap_or_else(|| inverse_survival(tc)),
                    xb.unwrap_or_else(|| inverse_survival(tb)),
                )
            }
        };
        let j10 = pair(sc1, sb0, xc1, xb0);
        let j01 = pair(sc0, sb1, xc0, xb1);
        let j11 = pair(sc1, sb1, xc1, xb1);
        let c_inc = ((j00 - j10) + (j01 - j11)).max_val(T::zero()) * 0.5;
        let b_inc = ((j00 - j01) + (j10 - j11)).max_val(T::zero()) * 0.5;
        let df = curve.discount_factor(t);
        cva += lc * ep * df * c_inc;
        dva -= ls * en * df * b_inc;
        fva += fs * (ep + en) * df * j11 * T::from_f64(dt);
        sc0 = sc1;
        sb0 = sb1;
        xc0 = xc1;
        xb0 = xb1;
        j00 = j11;
    }
    let epe = if let Some(&last) = cube.times.last() {
        let mut acc = T::zero();
        let mut pt = 0.0;
        let mut pe = T::zero();
        for (&t, &x) in cube.times.iter().zip(&ee) {
            acc += (pe + x) * (t - pt).max(0.0) * 0.5;
            pt = t;
            pe = x;
        }
        if last > 0.0 {
            acc / T::from_f64(last)
        } else {
            T::zero()
        }
    } else {
        T::zero()
    };
    XvaReport {
        ee,
        ene,
        pfe_95: pfe,
        epe,
        cva,
        dva,
        fva,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultiCurrencyCsaSpec<T: Real = f64> {
    pub eligible_currency_spreads: Vec<T>,
    pub spread_vols: Vec<T>,
    pub cross_currency_corr: T,
    pub collateral_balance_profile: Vec<T>,
    pub payment_times: Vec<f64>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MultiCurrencyColvaReport<T: Real> {
    pub intrinsic_ctd_colva: T,
    pub switch_option_colva: T,
    pub total_ctd_colva: T,
    pub effective_ctd_spread: T,
}

pub fn compute_multicurrency_ctd_colva<T: Real>(
    s: &MultiCurrencyCsaSpec<T>,
) -> MultiCurrencyColvaReport<T> {
    let n = s.payment_times.len();
    let m_ccy = s.eligible_currency_spreads.len();
    if m_ccy == 0 || n == 0 {
        return MultiCurrencyColvaReport {
            intrinsic_ctd_colva: T::zero(),
            switch_option_colva: T::zero(),
            total_ctd_colva: T::zero(),
            effective_ctd_spread: T::zero(),
        };
    }
    let rho = s
        .cross_currency_corr
        .max_val(T::from_f64(-1.0 / (m_ccy.max(2) as f64 - 1.0) + 1e-4))
        .min_val(T::from_f64(0.999));
    let mut mx = s.eligible_currency_spreads[0];
    for &sp in &s.eligible_currency_spreads[1..] {
        let diff = sp - mx;
        mx = (mx + sp + (diff * diff + T::from_f64(1e-16)).sqrt()) * 0.5;
    }

    let mut intr = T::zero();
    let mut sw = T::zero();
    let mut bal = T::zero();
    let mut prev_t = 0.0;
    let vols: Vec<T> = s
        .spread_vols
        .iter()
        .take(m_ccy)
        .map(|&v| (v * v + T::from_f64(1e-16)).sqrt())
        .chain(std::iter::repeat(T::zero()))
        .take(m_ccy)
        .collect();
    let vol_sq: Vec<T> = vols.iter().map(|&v| v * v).collect();
    let mut cov_y = vec![T::zero(); m_ccy];

    for i in 0..n {
        let t_f64 = s.payment_times[i].max(prev_t);
        let dt = (t_f64 - prev_t).max(0.0);
        prev_t = t_f64;
        let t = T::from_f64(t_f64);

        let mut mu_y = s.eligible_currency_spreads[0];
        let mut var_y = vol_sq[0] * t;
        cov_y[0] = var_y;
        for k in 1..m_ccy {
            cov_y[k] = rho * vols[0] * vols[k] * t;
        }

        for j in 1..m_ccy {
            let mu_x = s.eligible_currency_spreads[j];
            let var_x = vol_sq[j] * t;
            let cov_yx = cov_y[j];
            let a2 = (var_y + var_x - cov_yx * 2.0).max_val(T::zero());
            let a = (a2 + T::from_f64(1e-16)).sqrt();
            let alpha = (mu_y - mu_x) / a;
            let p = alpha.norm_cdf();
            let q = T::one() - p;
            let phi = alpha.norm_pdf();

            let mu_next = mu_y * p + mu_x * q + a * phi;
            let ey2 =
                (mu_y * mu_y + var_y) * p + (mu_x * mu_x + var_x) * q + (mu_y + mu_x) * a * phi;
            let var_next = (ey2 - mu_next * mu_next).max_val(T::zero());

            for k in (j + 1)..m_ccy {
                let cov_xk = rho * vols[j] * vols[k] * t;
                cov_y[k] = cov_y[k] * p + cov_xk * q;
            }
            mu_y = mu_next;
            var_y = var_next;
        }

        let em = mu_y.max_val(mx);
        let b = s
            .collateral_balance_profile
            .get(i)
            .copied()
            .unwrap_or(T::one());
        intr += mx * b * dt;
        sw += (em - mx) * b * dt;
        bal += b * dt;
    }
    let total = intr + sw;
    let eff = total / bal.max_val(T::from_f64(1e-14));
    MultiCurrencyColvaReport {
        intrinsic_ctd_colva: intr,
        switch_option_colva: sw,
        total_ctd_colva: total,
        effective_ctd_spread: eff,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TurlakovWwrSpec<T: Real = f64> {
    pub times: Vec<f64>,
    pub base_epe: Vec<T>,
    pub stressed_epe: Vec<T>,
    pub base_mtm: Vec<T>,
    pub stressed_mtm: Vec<T>,
    pub sovereign_hazard_rate: T,
    pub counterparty_hazard_rate: T,
    pub crisis_prob_threshold: T,
    pub coupling_lambda: T,
    pub lgd: T,
    pub base_funding_spread: T,
    pub stressed_funding_spread: T,
    pub discount_rate: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TurlakovWwrReport<T: Real> {
    pub wwr_cva: T,
    pub base_cva: T,
    pub wwr_fva: T,
    pub base_fva: T,
}

pub fn compute_turlakov_wwr_cva_fva<T: Real>(s: &TurlakovWwrSpec<T>) -> TurlakovWwrReport<T> {
    let n = s.times.len().min(s.base_epe.len());
    let mut wc = T::zero();
    let mut bc = T::zero();
    let mut wf = T::zero();
    let mut bf = T::zero();
    let mut prev_t = 0.0;
    let p_thresh = s.crisis_prob_threshold.max_val(T::from_f64(1e-12));
    let lam_c = s.coupling_lambda.max_val(T::zero()).min_val(T::one());
    let mut surv_prev = T::one();

    for i in 0..n {
        let t = s.times[i].max(prev_t);
        let dt = T::from_f64((t - prev_t).max(0.0));
        let ps = T::one() - (-s.sovereign_hazard_rate * t).exp();
        let w_normal = T::one() - (ps / p_thresh).tanh();
        let w_crisis = T::one() - w_normal;
        let w_stress = lam_c * w_crisis;

        let base_e = s.base_epe[i];
        let stress_e = s.stressed_epe.get(i).copied().unwrap_or(base_e);
        let eff_epe = base_e * (T::one() - w_stress) + stress_e * w_stress;

        let df = (-s.discount_rate * t).exp();
        let surv_curr = (-s.counterparty_hazard_rate * t).exp();
        let dpd = (surv_prev - surv_curr).max_val(T::zero());

        bc += s.lgd * dpd * df * base_e;
        wc += s.lgd * dpd * df * eff_epe;

        let mt = s.base_mtm.get(i).copied().unwrap_or(T::zero());
        let sm = s.stressed_mtm.get(i).copied().unwrap_or(mt);
        let base_fund = mt * s.base_funding_spread;
        let stress_fund = sm * s.stressed_funding_spread;
        let eff_fund = base_fund * (T::one() - w_stress) + stress_fund * w_stress;

        bf += base_fund * df * dt;
        wf += eff_fund * df * dt;
        surv_prev = surv_curr;
        prev_t = t;
    }
    TurlakovWwrReport {
        wwr_cva: wc,
        base_cva: bc,
        wwr_fva: wf,
        base_fva: bf,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compute_kva<T: Real>(
    cube: &NpvCube<T>,
    curve: &impl YieldTermStructure<T>,
    csa: Option<&CsaSpec>,
    hc: T,
    hs: T,
    cpty_risk_weight: T,
    capital_ratio: T,
    hurdle_rate: T,
    add_on_profile: Option<&[T]>,
) -> T {
    let mut kva = T::zero();
    for k in 0..cube.times.len() {
        let t = cube.times[k];
        let prev = if k == 0 { 0.0 } else { cube.times[k - 1] };
        let dt = (t - prev).max(0.0);
        let mut ee = T::zero();
        for p in 0..cube.n_paths {
            let mut pos = T::zero();
            for ns in 0..cube.n_netting_sets {
                let x = cube.time_slice(ns, k)[p];
                pos += if let Some(c) = csa {
                    collateralized_exposure(x, c.threshold_cpty, c.mta)
                } else {
                    x.max_val(T::zero())
                };
            }
            ee += pos;
        }
        ee /= T::from_f64(cube.n_paths.max(1) as f64);
        let addon = add_on_profile
            .and_then(|x| x.get(k).copied())
            .unwrap_or(T::zero());
        let ead = T::from_f64(1.4) * (ee + addon);
        let capital = T::from_f64(12.5) * cpty_risk_weight * capital_ratio * ead;
        kva += hurdle_rate * curve.discount_factor(t) * (-(hc + hs) * t).exp() * capital * dt;
    }
    kva
}

#[allow(clippy::too_many_arguments)]
pub fn compute_xva_with_wwr<T: Real>(
    cube: &NpvCube<T>,
    curve: &impl YieldTermStructure<T>,
    csa: Option<&CsaSpec>,
    hc: T,
    lc: T,
    hs: T,
    ls: T,
    fs: T,
    wwr_sensitivity: T,
) -> XvaReport<T> {
    let mut ee = Vec::with_capacity(cube.times.len());
    let mut ene = Vec::with_capacity(cube.times.len());
    let mut pfe = Vec::with_capacity(cube.times.len());
    let mut sc_prev = vec![T::one(); cube.n_paths];
    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fva = T::zero();
    let mut pos = Vec::with_capacity(cube.n_paths);
    let mut neg = Vec::with_capacity(cube.n_paths);
    let mut beta = Vec::with_capacity(cube.n_paths);
    let mut sc = Vec::with_capacity(cube.n_paths);
    let mut raw = Vec::with_capacity(cube.n_paths);
    let mut sb_prev = T::one();
    let den = T::from_f64(cube.n_paths.max(1) as f64);
    let mut prev_target = T::one();
    for k in 0..cube.times.len() {
        let t = cube.times[k];
        let prev = if k == 0 { 0.0 } else { cube.times[k - 1] };
        let dt = (t - prev).max(0.0);
        pos.clear();
        neg.clear();
        for p in 0..cube.n_paths {
            let mut po = T::zero();
            let mut ne = T::zero();
            for ns in 0..cube.n_netting_sets {
                let x = cube.time_slice(ns, k)[p];
                if let Some(c) = csa {
                    po += collateralized_exposure(x, c.threshold_cpty, c.mta);
                    ne -= collateralized_exposure(-x, c.threshold_self, c.mta);
                } else {
                    po += x.max_val(T::zero());
                    ne += x.min_val(T::zero());
                }
            }
            pos.push(po);
            neg.push(ne);
        }
        let mean = pos.iter().copied().fold(T::zero(), |a, x| a + x) / den;
        beta.clear();
        for x in &pos {
            let z = (wwr_sensitivity * (*x - mean))
                .max_val(T::from_f64(-20.0))
                .min_val(T::from_f64(20.0));
            beta.push(z.exp() * dt);
        }
        sc.clear();
        let target = (-hc * t).exp();
        if dt <= 0.0 {
            sc.extend_from_slice(&sc_prev);
        } else {
            let mean_sc = sc_prev
                .iter()
                .zip(&beta)
                .fold(T::zero(), |a, (s, b)| a + *s * *b)
                / (den * T::from_f64(dt));
            let mut u_val = (hc.val() * prev_target.val() / mean_sc.val().max(1e-12)).max(1e-12);
            for _ in 0..6 {
                let mut g = 0.0;
                let mut gp = 0.0;
                for p in 0..cube.n_paths {
                    let e = (-u_val * beta[p].val()).exp();
                    g += sc_prev[p].val() * e;
                    gp -= sc_prev[p].val() * beta[p].val() * e;
                }
                g = g / den.val() - target.val();
                gp /= den.val();
                if gp.abs() > 1e-14 {
                    u_val = (u_val - g / gp).max(1e-12);
                }
            }
            let mut u = T::from_f64(u_val);
            for _ in 0..2 {
                let mut g = T::zero();
                let mut gp = T::zero();
                for p in 0..cube.n_paths {
                    let e = (-u * beta[p]).exp();
                    g += sc_prev[p] * e;
                    gp -= sc_prev[p] * beta[p] * e;
                }
                g = g / den - target;
                gp /= den;
                if gp.val().abs() > 1e-14 {
                    u = (u - g / gp).max_val(T::from_f64(1e-12));
                }
            }
            for p in 0..cube.n_paths {
                sc.push(sc_prev[p] * (-u * beta[p]).exp());
            }
        }
        let e = mean;
        let n = neg.iter().copied().fold(T::zero(), |a, x| a + x) / den;
        raw.clear();
        raw.extend(pos.iter().map(|x| x.val()));
        raw.sort_by(f64::total_cmp);
        let idx = (0.95 * (raw.len().saturating_sub(1) as f64)).round() as usize;
        ee.push(e);
        ene.push(n);
        pfe.push(raw.get(idx).copied().unwrap_or(0.));
        let df = curve.discount_factor(t);
        let sb = (-hs * t).exp();
        let dsb = sb_prev - sb;
        let mut cva_step = T::zero();
        let mut dva_step = T::zero();
        let mut fva_step = T::zero();
        for p in 0..cube.n_paths {
            cva_step += pos[p] * (sc_prev[p] - sc[p]);
            dva_step += neg[p] * dsb * sc_prev[p];
            fva_step += (pos[p] + neg[p]) * sc[p];
        }
        cva += lc * df * sb_prev * cva_step / den;
        dva -= ls * df * dva_step / den;
        fva += fs * df * sb * fva_step / den * dt;
        std::mem::swap(&mut sc_prev, &mut sc);
        sb_prev = sb;
        prev_target = target;
    }
    let epe = if let Some(&last) = cube.times.last() {
        if last > 0.0 {
            let mut integral = T::zero();
            let mut prev_t = 0.0;
            let mut prev_e = T::zero();
            for (t, e_t) in cube.times.iter().copied().zip(ee.iter().copied()) {
                let dt_t = (t - prev_t).max(0.0);
                integral += (prev_e + e_t) * T::from_f64(0.5 * dt_t);
                prev_t = t;
                prev_e = e_t;
            }
            integral / T::from_f64(last)
        } else {
            T::zero()
        }
    } else {
        T::zero()
    };
    XvaReport {
        ee,
        ene,
        pfe_95: pfe,
        epe,
        cva,
        dva,
        fva,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CsaTerms<T: Real> {
    pub collateral: T,
    pub threshold: T,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XvaCloseOutConvention {
    RiskFree,
    Replacement,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilateralFundingSpec<T: Real> {
    pub lgd_counterparty: T,
    pub lgd_own: T,
    pub funding_borrow_spread: T,
    pub funding_lend_spread: T,
    pub collateral_pay_spread: T,
    pub collateral_rec_spread: T,
    pub close_out: XvaCloseOutConvention,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilateralXvaReport<T: Real> {
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub colva: T,
    pub total_xva: T,
    pub fixed_point_iterations: usize,
}
pub fn compute_bilateral_xva<T: Real>(
    cube: &NpvCube<T>,
    csa: Option<&CsaTerms<T>>,
    ois_dfs: &[T],
    cpty_survival: &[T],
    own_survival: &[T],
    spec: &BilateralFundingSpec<T>,
) -> BilateralXvaReport<T> {
    let mut cva = T::zero();
    let mut dva = T::zero();
    let mut fca = T::zero();
    let mut fba = T::zero();
    let mut colva = T::zero();
    let mut u_cont = T::zero();
    let mut iterations = 0;
    let den = T::from_f64(cube.n_paths.max(1) as f64);
    let ns_count = T::from_f64(cube.n_netting_sets.max(1) as f64);
    let mut collateral_x = vec![T::zero(); cube.n_paths * cube.n_netting_sets];
    for k in (0..cube.times.len()).rev() {
        let t = cube.times[k];
        let prev = if k == 0 { 0.0 } else { cube.times[k - 1] };
        let dt = t - prev;
        if dt <= 0.0 {
            continue;
        }
        let df = ois_dfs.get(k).copied().unwrap_or(T::one());
        let sc0 = if k == 0 {
            T::one()
        } else {
            cpty_survival.get(k - 1).copied().unwrap_or(T::one())
        };
        let sc = cpty_survival.get(k).copied().unwrap_or(sc0);
        let sb0 = if k == 0 {
            T::one()
        } else {
            own_survival.get(k - 1).copied().unwrap_or(T::one())
        };
        let sb = own_survival.get(k).copied().unwrap_or(sb0);
        let max_iter = match spec.close_out {
            XvaCloseOutConvention::RiskFree => 1,
            XvaCloseOutConvention::Replacement => 8,
        };
        let mut u_k = match spec.close_out {
            XvaCloseOutConvention::RiskFree => T::zero(),
            XvaCloseOutConvention::Replacement => u_cont / df.max_val(T::from_f64(1e-12)),
        };
        let mut cv = T::zero();
        let mut dv = T::zero();
        let mut fc = T::zero();
        let mut fb = T::zero();
        let mut collateral_pos = T::zero();
        let mut collateral_neg = T::zero();
        for p in 0..cube.n_paths {
            for ns in 0..cube.n_netting_sets {
                let v = cube.time_slice(ns, k)[p];
                let x = if let Some(c) = csa {
                    c.collateral + (v - c.collateral - c.threshold).max_val(T::zero())
                        - (-v + c.collateral - c.threshold).max_val(T::zero())
                } else {
                    T::zero()
                };
                collateral_x[p * cube.n_netting_sets + ns] = x;
                collateral_pos += x.max_val(T::zero());
                collateral_neg += (-x).max_val(T::zero());
            }
        }
        collateral_pos /= den;
        collateral_neg /= den;
        let dt_t = T::from_f64(dt);
        let df_sc_sb_dt = df * sc * sb * dt_t;
        let cva_mult = spec.lgd_counterparty * df * sb0 * (sc0 - sc);
        let dva_mult = spec.lgd_own * df * sc0 * (sb0 - sb);
        let fca_mult = spec.funding_borrow_spread * df_sc_sb_dt;
        let fba_mult = spec.funding_lend_spread * df_sc_sb_dt;
        let co = (spec.collateral_pay_spread * collateral_pos
            + spec.collateral_rec_spread * collateral_neg)
            * df_sc_sb_dt;
        for _ in 0..max_iter {
            let mut pos = T::zero();
            let mut neg = T::zero();

            let u_ns = u_k / ns_count;
            for p in 0..cube.n_paths {
                for ns in 0..cube.n_netting_sets {
                    let v = cube.time_slice(ns, k)[p];
                    let x = collateral_x[p * cube.n_netting_sets + ns];
                    let e = v - u_ns - x;
                    pos += e.max_val(T::zero());
                    neg += (-e).max_val(T::zero());
                }
            }
            pos /= den;
            neg /= den;
            cv = cva_mult * pos;
            dv = dva_mult * neg;
            fc = fca_mult * pos;
            fb = fba_mult * neg;
            if matches!(spec.close_out, XvaCloseOutConvention::Replacement) {
                let step_xva = cv - dv + fc - fb + co;
                let next_u = (u_cont + step_xva) / df.max_val(T::from_f64(1e-12));
                iterations += 1;
                if (next_u - u_k).abs().val() < 1e-12 {
                    u_k = next_u;
                    break;
                }
                u_k = next_u;
            }
        }
        u_cont += cv - dv + fc - fb + co;
        cva += cv;
        dva += dv;
        fca += fc;
        fba += fb;
        colva += co;
    }
    let total = cva - dva + fca - fba + colva;
    BilateralXvaReport {
        cva,
        dva,
        fca,
        fba,
        colva,
        total_xva: total,
        fixed_point_iterations: iterations,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MporCollateralSpec<T: Real = f64> {
    pub csa: CsaSpec,
    pub mpor_years: f64,
    pub unpaid_cashflow_weight: T,
}
#[allow(clippy::too_many_arguments)]
pub fn compute_mpor_xva<T: Real>(
    cube: &NpvCube<T>,
    period_cashflows: Option<&[T]>,
    curve: &impl YieldTermStructure<T>,
    s: &MporCollateralSpec<T>,
    hc: T,
    lc: T,
    hs: T,
    ls: T,
    fs: T,
) -> XvaReport<T> {
    let has_cf = period_cashflows.is_some_and(|c| !c.is_empty());
    if s.mpor_years <= 0.0 && !has_cf {
        return compute_xva(cube, curve, Some(&s.csa), hc, lc, hs, ls, fs);
    }
    if cube.times.is_empty() || cube.n_paths == 0 || cube.n_netting_sets == 0 {
        return compute_xva(cube, curve, Some(&s.csa), hc, lc, hs, ls, fs);
    }
    let mut adj = NpvCube::new(cube.n_netting_sets, cube.times.clone(), cube.n_paths);
    for (k, &t) in cube.times.iter().enumerate() {
        let lag = (t - s.mpor_years.max(0.0)).max(0.0);
        let j = cube
            .times
            .partition_point(|x| *x <= lag)
            .min(cube.times.len().saturating_sub(1));
        let alpha0 = if cube.times[0] > 1e-12 {
            (lag / cube.times[0]).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let alpha = if j == 0 {
            0.0
        } else {
            ((lag - cube.times[j - 1]) / (cube.times[j] - cube.times[j - 1]).max(1e-12))
                .clamp(0.0, 1.0)
        };
        let cf = period_cashflows
            .and_then(|c| c.get(k))
            .copied()
            .unwrap_or_else(T::zero)
            * s.unpaid_cashflow_weight;
        for ns in 0..cube.n_netting_sets {
            let slice_k = cube.time_slice(ns, k);
            if j == 0 {
                let slice_0 = cube.time_slice(ns, 0);
                for p in 0..cube.n_paths {
                    let v = slice_k[p];
                    let vl = slice_0[p] * alpha0;
                    let held = vl - s.csa.collateralized_exposure(vl);
                    adj.set(ns, k, p, v + cf - held);
                }
            } else {
                let slice_jm1 = cube.time_slice(ns, j - 1);
                let slice_j = cube.time_slice(ns, j);
                for p in 0..cube.n_paths {
                    let v = slice_k[p];
                    let vl = slice_jm1[p] * (1.0 - alpha) + slice_j[p] * alpha;
                    let held = vl - s.csa.collateralized_exposure(vl);
                    adj.set(ns, k, p, v + cf - held);
                }
            }
        }
    }
    compute_xva(&adj, curve, None, hc, lc, hs, ls, fs)
}
pub fn price_contingent_cds<T: Real>(
    cube: &NpvCube<T>,
    netting_set_idx: usize,
    csa: Option<&CsaSpec>,
    curve: &impl YieldTermStructure<T>,
    hazard_rate: T,
    loss_given_default: T,
    running_spread: T,
) -> (T, T, T) {
    // Empty cubes/netting sets are valid for report pipelines that build a
    // portfolio incrementally. Return a zero quote before subtracting from
    // the netting-set count or indexing an empty cube.
    if cube.n_netting_sets == 0 || cube.n_paths == 0 || cube.times.is_empty() {
        return (T::zero(), T::zero(), T::zero());
    }
    let mut prot = T::zero();
    let mut prem = T::zero();
    let mut prev = T::one();
    let ns = netting_set_idx.min(cube.n_netting_sets - 1);
    for (k, &t) in cube.times.iter().enumerate() {
        let mut e = T::zero();
        let slice = cube.time_slice(ns, k);
        for &v in slice.iter().take(cube.n_paths) {
            let x = if let Some(c) = csa {
                c.collateralized_exposure(v)
            } else {
                v
            };
            e += x.max_val(T::zero());
        }
        e /= T::from_f64(cube.n_paths.max(1) as f64);
        let q = (-hazard_rate * T::from_f64(t)).exp();
        let df = curve.discount_factor(t);
        prot += df * loss_given_default * e * (prev - q);
        let dt = if k == 0 { t } else { t - cube.times[k - 1] };
        prem += df * e * (prev + q) * 0.5 * T::from_f64(dt);
        prev = q;
    }
    let annuity = prem;
    let premium = annuity * running_spread;
    let fair = if annuity.val().abs() > 1e-14 {
        prot / annuity
    } else {
        T::zero()
    };
    (prot, premium, fair)
}

#[derive(Clone, Debug, PartialEq)]
pub enum ContingentCdsError {
    NettingSetOutOfRange,
    NonFiniteInput(String),
    InvalidTimeGrid,
}

impl std::fmt::Display for ContingentCdsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NettingSetOutOfRange => {
                f.write_str("contingent CDS netting-set index is out of range")
            }
            Self::NonFiniteInput(name) => write!(f, "non-finite contingent CDS input: {name}"),
            Self::InvalidTimeGrid => f.write_str("contingent CDS cube times are not increasing"),
        }
    }
}

impl std::error::Error for ContingentCdsError {}

/// Checked contingent-CDS pricer.  Unlike the compatibility wrapper above,
/// this path rejects an out-of-range netting-set index instead of pricing the
/// last CSA by clamping it.
pub fn try_price_contingent_cds<T: Real>(
    cube: &NpvCube<T>,
    netting_set_idx: usize,
    csa: Option<&CsaSpec>,
    curve: &impl YieldTermStructure<T>,
    hazard_rate: T,
    loss_given_default: T,
    running_spread: T,
) -> Result<(T, T, T), ContingentCdsError> {
    if cube.n_netting_sets == 0 || cube.n_paths == 0 || cube.times.is_empty() {
        return Ok((T::zero(), T::zero(), T::zero()));
    }
    if netting_set_idx >= cube.n_netting_sets {
        return Err(ContingentCdsError::NettingSetOutOfRange);
    }
    if cube.data.iter().any(|x| !x.all_lanes_finite()) {
        return Err(ContingentCdsError::NonFiniteInput("cube data".into()));
    }
    if cube.times.iter().any(|t| !t.is_finite() || *t < 0.0)
        || cube.times.windows(2).any(|w| w[1] <= w[0])
    {
        return Err(ContingentCdsError::InvalidTimeGrid);
    }
    for (name, value) in [
        ("hazard rate", hazard_rate),
        ("loss given default", loss_given_default),
        ("running spread", running_spread),
    ] {
        if !value.all_lanes_finite() {
            return Err(ContingentCdsError::NonFiniteInput(name.into()));
        }
    }
    if hazard_rate.val() < 0.0 || !(0.0..=1.0).contains(&loss_given_default.val()) {
        return Err(ContingentCdsError::NonFiniteInput(
            "credit parameters".into(),
        ));
    }
    if let Some(c) = csa
        && (!c.threshold_cpty.is_finite()
            || !c.threshold_self.is_finite()
            || !c.mta.is_finite()
            || c.threshold_cpty < 0.0
            || c.threshold_self < 0.0
            || c.mta < 0.0)
    {
        return Err(ContingentCdsError::NonFiniteInput("CSA terms".into()));
    }
    let mut prot = T::zero();
    let mut prem = T::zero();
    let mut prev = T::one();
    for (k, &t) in cube.times.iter().enumerate() {
        let mut e = T::zero();
        for &v in cube
            .time_slice(netting_set_idx, k)
            .iter()
            .take(cube.n_paths)
        {
            let x = csa.map_or(v, |c| c.collateralized_exposure(v));
            e += x.max_val(T::zero());
        }
        e /= T::from_f64(cube.n_paths as f64);
        let q = (-hazard_rate * t).exp();
        let df = curve.discount_factor(t);
        prot += df * loss_given_default * e * (prev - q);
        let dt = if k == 0 { t } else { t - cube.times[k - 1] };
        prem += df * e * (prev + q) * 0.5 * dt;
        prev = q;
    }
    let fair = if prem.val().abs() > 1e-14 {
        prot / prem
    } else {
        T::zero()
    };
    let premium = prem * running_spread;
    if ![prot, premium, fair].iter().all(|x| x.all_lanes_finite()) {
        return Err(ContingentCdsError::NonFiniteInput(
            "contingent CDS output".into(),
        ));
    }
    Ok((prot, premium, fair))
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrigoVrinsWwmCvaSpec<T: Real = f64> {
    pub times: Vec<f64>,
    pub discount_rate: T,
    pub base_mtm_profile: Vec<T>,
    pub exposure_vol_nu: T,
    pub is_brownian_bridge_swap: bool,
    pub y0: T,
    pub cir_kappa: T,
    pub cir_theta: T,
    pub cir_vol: T,
    pub intensity_shift_psi: T,
    pub wwr_correlation: T,
    pub lgd: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrigoVrinsWwmCvaReport<T: Real = f64> {
    pub wwm_cva: T,
    pub independent_cva: T,
    pub wwr_cva_surcharge: T,
    pub survival_probabilities: Vec<T>,
    pub wwm_drift_shifts: Vec<T>,
    pub wwm_epe_profile: Vec<T>,
}

fn brigo_vrins_cir_survival<T: Real>(y0: T, kappa: T, theta: T, psi: T, t: f64, s2: T, h: T) -> T {
    if t <= 1e-12 {
        return T::one();
    }
    let e_ht = (h * t).exp();
    let denom = h + (kappa + h) * (e_ht - T::one()) * 0.5;
    let b_t = (e_ht - T::one()) / denom;
    let log_a = (kappa * theta * 2.0 / s2)
        * (h * ((kappa + h) * (0.5 * t)).exp() / denom)
            .max_val(T::from_f64(1e-14))
            .ln();
    (log_a - b_t * y0 - psi * t).exp()
}

struct BrigoVrinsThetaArgs<T: Real> {
    y0: T,
    kappa: T,
    theta: T,
    kappa_theta: T,
    psi: T,
    rho_nu_sig: T,
    s: f64,
    t: f64,
    h: T,
}

fn brigo_vrins_theta_drift<T: Real>(args: BrigoVrinsThetaArgs<T>) -> T {
    let tau = (args.t - args.s).max(0.0);
    let e_ht = (args.h * tau).exp();
    let denom = args.h + (args.kappa + args.h) * (e_ht - T::one()) * 0.5;
    let b_cir = (e_ht - T::one()) / denom;
    let h_over_d = args.h / denom;
    let bt_cir = e_ht * h_over_d * h_over_d;
    let e_ks = (-args.kappa * args.s).exp();
    let lam_bar =
        (args.psi + args.y0 * e_ks + args.theta * (T::one() - e_ks)).max_val(T::from_f64(1e-8));
    let denom_wwm = (bt_cir * lam_bar - args.psi + bt_cir * args.psi + args.kappa_theta * b_cir)
        .max_val(T::from_f64(1e-12));
    args.rho_nu_sig * lam_bar.sqrt() * (bt_cir / denom_wwm - b_cir)
}

/// Brigo & Vrins (2018) Wrong-Way Measure (`WWM`) CIR++ drift-adjusted analytical CVA
/// without Monte Carlo (`papers/48_Brigo_Vrins_2018_Disentangling_Wrong_Way_Risk_CVA.pdf`, Eqs. 16-21).
pub fn compute_brigo_vrins_wwm_cva<T: Real>(
    spec: &BrigoVrinsWwmCvaSpec<T>,
) -> BrigoVrinsWwmCvaReport<T> {
    const GL4_X: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_3,
        0.339_981_043_584_856_3,
        0.861_136_311_594_052_6,
    ];
    const GL4_W: [f64; 4] = [
        0.347_854_845_137_453_8,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_8,
    ];
    let n = spec.times.len().min(spec.base_mtm_profile.len());
    if n == 0 {
        return BrigoVrinsWwmCvaReport {
            wwm_cva: T::zero(),
            independent_cva: T::zero(),
            wwr_cva_surcharge: T::zero(),
            survival_probabilities: Vec::new(),
            wwm_drift_shifts: Vec::new(),
            wwm_epe_profile: Vec::new(),
        };
    }
    let t_max = (spec.times[n - 1] + 0.5).max(1.0);
    let mut wwm_cva = T::zero();
    let mut ind_cva = T::zero();
    let mut surv_probs = Vec::with_capacity(n);
    let mut drift_shifts = Vec::with_capacity(n);
    let mut wwm_epe = Vec::with_capacity(n);
    let mut prev_g = T::one();
    let s2 = (spec.cir_vol * spec.cir_vol).max_val(T::from_f64(1e-14));
    let h = (spec.cir_kappa * spec.cir_kappa + s2 * 2.0).sqrt();
    let kappa_theta = spec.cir_kappa * spec.cir_theta;
    let rho_nu_sig = spec.wwr_correlation * spec.exposure_vol_nu * spec.cir_vol;

    for k in 0..n {
        let tk = spec.times[k].max(1e-4);
        let g_k = brigo_vrins_cir_survival(
            spec.y0,
            spec.cir_kappa,
            spec.cir_theta,
            spec.intensity_shift_psi,
            tk,
            s2,
            h,
        );
        let mid = 0.5 * tk;
        let half = 0.5 * tk;
        let mut shift = T::zero();
        for m in 0..4 {
            let u = mid + half * GL4_X[m];
            let th_u = brigo_vrins_theta_drift(BrigoVrinsThetaArgs {
                y0: spec.y0,
                kappa: spec.cir_kappa,
                theta: spec.cir_theta,
                kappa_theta,
                psi: spec.intensity_shift_psi,
                rho_nu_sig,
                s: u,
                t: tk,
                h,
            });
            if spec.is_brownian_bridge_swap {
                let bridge_factor = (t_max - tk) / (t_max - u).max(1e-6);
                shift += th_u * (bridge_factor * half * GL4_W[m]);
            } else {
                shift += th_u * (half * GL4_W[m]);
            }
        }
        let sig_v = if spec.is_brownian_bridge_swap {
            (spec.exposure_vol_nu * (tk * (1.0 - tk / t_max).max(0.05)).sqrt())
                .max_val(T::from_f64(1e-8))
        } else {
            (spec.exposure_vol_nu * tk.sqrt()).max_val(T::from_f64(1e-8))
        };
        let mu_ind = spec.base_mtm_profile[k];
        let mu_wwm = mu_ind + shift;
        let d_ind = mu_ind / sig_v;
        let d_wwm = mu_wwm / sig_v;
        let epe_ind = mu_ind * d_ind.norm_cdf() + sig_v * d_ind.norm_pdf();
        let epe_w = mu_wwm * d_wwm.norm_cdf() + sig_v * d_wwm.norm_pdf();
        let df = (-spec.discount_rate * tk).exp();
        let dg = (prev_g - g_k).max_val(T::zero());
        ind_cva += spec.lgd * df * epe_ind * dg;
        wwm_cva += spec.lgd * df * epe_w * dg;

        surv_probs.push(g_k);
        drift_shifts.push(shift);
        wwm_epe.push(epe_w);
        prev_g = g_k;
    }

    BrigoVrinsWwmCvaReport {
        wwm_cva,
        independent_cva: ind_cva,
        wwr_cva_surcharge: wwm_cva - ind_cva,
        survival_probabilities: surv_probs,
        wwm_drift_shifts: drift_shifts,
        wwm_epe_profile: wwm_epe,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsymmetricRateXvaBandSpec<T: Real = f64> {
    pub maturity: f64,
    pub num_steps: usize,
    pub clean_claim_value: T,
    pub clean_delta_notional: T,
    pub asset_vol: T,
    pub collateral_alpha: T,
    pub dividend_discount_rate: T,
    pub repo_lend_rate: T,
    pub repo_borrow_rate: T,
    pub funding_lend_rate: T,
    pub funding_borrow_rate: T,
    pub collateral_lend_rate: T,
    pub collateral_borrow_rate: T,
    pub own_bond_yield_mu_i: T,
    pub cpty_bond_yield_mu_c: T,
    pub own_lgd: T,
    pub cpty_lgd: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AsymmetricRateXvaBandReport<T: Real = f64> {
    pub buyer_sub_hedging_xva: T,
    pub seller_super_hedging_xva: T,
    pub symmetric_benchmark_xva: T,
    pub buyer_reservation_price: T,
    pub seller_reservation_price: T,
    pub no_arbitrage_band_width: T,
    pub replicating_stock_delta_adj: T,
    pub replicating_own_bond_units: T,
    pub replicating_cpty_bond_units: T,
    pub no_arbitrage_satisfied: bool,
}

fn smooth_pos<T: Real>(x: T) -> T {
    let eps = T::from_f64(1e-6);
    (x + (x * x + eps * eps).sqrt()) * 0.5
}

/// Bichuch, Capponi & Sturm (2018) Arbitrage-Free Bilateral XVA Band $[V^-, V^+]$ & Risky-Bond
/// Replication (`papers/56_Bichuch_Capponi_Sturm_2018_Arbitrage_Free_XVA_Funding.pdf`, Theorems 4.7, 4.10 & Prop. 5.3).
pub fn compute_bichuch_capponi_sturm_xva_band<T: Real>(
    s: &AsymmetricRateXvaBandSpec<T>,
) -> AsymmetricRateXvaBandReport<T> {
    let t_mat = s.maturity.max(1e-4);
    let n_steps = s.num_steps.max(4);
    let dt = t_mat / n_steps as f64;
    let v_hat = s.clean_claim_value;
    let z_hat = s.clean_delta_notional * s.asset_vol;
    let alpha = s.collateral_alpha.max_val(T::zero()).min_val(T::one());
    let one_m_alpha = T::one() - alpha;

    let rf_plus = s.funding_lend_rate;
    let rf_minus = s.funding_borrow_rate;
    let rr_plus = s.repo_lend_rate;
    let rr_minus = s.repo_borrow_rate;
    let rc_plus = s.collateral_lend_rate;
    let rc_minus = s.collateral_borrow_rate;
    let mu_i = s.own_bond_yield_mu_i;
    let mu_c = s.cpty_bond_yield_mu_c;

    let no_arbitrage_satisfied = rr_plus.val() <= rr_minus.val() + 1e-12
        && rf_plus.val() <= rf_minus.val() + 1e-12
        && rr_plus.val() <= rf_plus.val() + 1e-12
        && rf_plus.val() <= rr_minus.val() + 1e-12
        && rf_minus.val() <= mu_i.val().min(mu_c.val()) + 1e-12;

    // Proposition 5.3 Symmetric-Rate Closed-Form Benchmark & Replicating Portfolio
    let rf_mid = (rf_plus + rf_minus) * 0.5;
    let rr_mid = (rr_plus + rr_minus) * 0.5;
    let rc_mid = (rc_plus + rc_minus) * 0.5;
    let eta = mu_i + mu_c - rf_mid;
    let rate_diff = (eta - rr_mid).max_val(T::from_f64(1e-8));
    let a_factor = (T::one() - (-rate_diff * t_mat).exp()) / rate_diff;
    let uncoll_pos = smooth_pos(one_m_alpha * v_hat);
    let uncoll_neg = smooth_pos(-one_m_alpha * v_hat);
    let sym_flow = ((rr_mid - rf_mid) + alpha * (rf_mid - rc_mid)) * v_hat
        + (mu_c - rf_mid) * s.cpty_lgd * uncoll_neg
        - (mu_i - rf_mid) * s.own_lgd * uncoll_pos;
    let sym_xva = a_factor * sym_flow;

    let ind_pos = smooth_pos(v_hat) / (v_hat.abs() + T::from_f64(1e-6));
    let ind_neg = smooth_pos(-v_hat) / (v_hat.abs() + T::from_f64(1e-6));
    let xi_stock = a_factor
        * ((rr_mid - rf_mid)
            + alpha * (rf_mid - rc_mid)
            + (mu_c - rf_mid) * s.cpty_lgd * one_m_alpha * ind_neg
            - (mu_i - rf_mid) * s.own_lgd * one_m_alpha * ind_pos)
        * s.clean_delta_notional;
    let xi_own_bond = (sym_xva + s.own_lgd * uncoll_pos) / (-mu_i * t_mat).exp();
    let xi_cpty_bond = (sym_xva - s.cpty_lgd * uncoll_neg) / (-mu_c * t_mat).exp();

    // Theorem 4.7 Reduced BSDE Drivers f^+(u) & f^-(u) integrated via exact exponential-Euler Picard recursion
    let rf_spread_half = (rf_minus - rf_plus).max_val(T::zero()) * 0.5;
    let rr_spread_half = (rr_minus - rr_plus).max_val(T::zero()) * 0.5;
    let rc_spread_half = (rc_minus - rc_plus).max_val(T::zero()) * 0.5;
    let theta_net = s.cpty_lgd * uncoll_neg - s.own_lgd * uncoll_pos;
    let abs_delta = (z_hat / s.asset_vol.max_val(T::from_f64(1e-6))).abs();
    let abs_coll = (alpha * v_hat).abs();
    let base_asym = rr_spread_half * abs_delta + rc_spread_half * abs_coll;
    let theta_plus_uncoll = theta_net + one_m_alpha * v_hat;
    let step_decay = (-rate_diff * dt).exp();
    let step_int = (T::one() - step_decay) / rate_diff;

    let mut u_plus = T::zero();
    let mut u_minus = T::zero();
    for _ in 0..n_steps {
        let mut next_p = u_plus;
        let mut next_m = u_minus;
        for _ in 0..6 {
            let gamma_p = theta_plus_uncoll - next_p;
            let abs_gamma_p = smooth_pos(gamma_p) + smooth_pos(-gamma_p);
            let asym_p = rf_spread_half * abs_gamma_p + base_asym;
            next_p = u_plus * step_decay + (sym_flow + asym_p) * step_int;

            let gamma_m = theta_plus_uncoll - next_m;
            let abs_gamma_m = smooth_pos(gamma_m) + smooth_pos(-gamma_m);
            let asym_m = rf_spread_half * abs_gamma_m + base_asym;
            next_m = u_minus * step_decay + (sym_flow - asym_m) * step_int;
        }
        u_plus = next_p;
        u_minus = next_m;
    }

    let seller_super = u_plus.max_val(u_minus);
    let buyer_sub = u_minus.min_val(u_plus);
    let width = (seller_super - buyer_sub).max_val(T::zero());

    AsymmetricRateXvaBandReport {
        buyer_sub_hedging_xva: buyer_sub,
        seller_super_hedging_xva: seller_super,
        symmetric_benchmark_xva: sym_xva,
        buyer_reservation_price: v_hat + buyer_sub,
        seller_reservation_price: v_hat + seller_super,
        no_arbitrage_band_width: width,
        replicating_stock_delta_adj: xi_stock,
        replicating_own_bond_units: xi_own_bond,
        replicating_cpty_bond_units: xi_cpty_bond,
        no_arbitrage_satisfied,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrepeyBieleckiMarshallOlkinBilateralXvaSpec<T: Real = f64> {
    pub times: Vec<T>,
    pub expected_positive_exposure: Vec<T>,
    pub expected_negative_exposure: Vec<T>,
    pub risk_free_rate: T,
    pub lambda_institution_idio: T,
    pub lambda_counterparty_idio: T,
    pub lambda_common_shock_12: T,
    pub recovery_institution: T,
    pub recovery_counterparty: T,
    pub recovery_counterparty_simultaneous: T,
    pub gap_exposure_multiplier: T,
    pub funding_borrowing_spread: T,
    pub funding_lending_spread: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrepeyBieleckiMarshallOlkinBilateralXvaReport<T: Real = f64> {
    pub total_first_to_default_intensity: T,
    pub kendall_tau_default_correlation: T,
    pub simultaneous_default_prob_to_maturity: T,
    pub cva_idiosyncratic: T,
    pub cva_common_shock_contagion: T,
    pub bilateral_cva_total: T,
    pub bilateral_dva: T,
    pub bilateral_fva: T,
    pub total_bilateral_xva: T,
    pub independent_copula_cva_bias: T,
}
pub fn compute_crepey_bielecki_marshall_olkin_bilateral_xva<T: Real>(
    s: &CrepeyBieleckiMarshallOlkinBilateralXvaSpec<T>,
) -> CrepeyBieleckiMarshallOlkinBilateralXvaReport<T> {
    let lb = s.lambda_institution_idio.max_val(T::zero());
    let lc = s.lambda_counterparty_idio.max_val(T::zero());
    let l12 = s.lambda_common_shock_12.max_val(T::zero());
    let lt = (lb + lc + l12).max_val(T::from_f64(1e-12));
    let li = (lb + l12 + lc + l12).max_val(T::from_f64(1e-12));
    let lc_over_lt = lc / lt;
    let l12_over_lt = l12 / lt;
    let lb12_over_lt = (lb + l12) / lt;
    let lc12_over_li = (lc + l12) / li;
    let cva_idio_multiplier = (T::one() - s.recovery_counterparty) * lc_over_lt;
    let cva_common_multiplier = (T::one() - s.recovery_counterparty_simultaneous)
        * l12_over_lt
        * (T::one() + s.gap_exposure_multiplier);
    let dva_multiplier = (T::one() - s.recovery_institution) * lb12_over_lt;
    let independent_cva_multiplier = (T::one() - s.recovery_counterparty) * lc12_over_li;
    let tau = l12 / lt;
    let mut ci = T::zero();
    let mut cc = T::zero();
    let mut dva = T::zero();
    let mut fva = T::zero();
    let mut indep = T::zero();
    let mut prev = T::zero();
    let mut sp = T::one();
    let mut spi = T::one();
    let n = s
        .times
        .len()
        .min(s.expected_positive_exposure.len())
        .min(s.expected_negative_exposure.len());
    for k in 0..n {
        let t = s.times[k];
        let dt = (t - prev).max_val(T::zero());
        let sk = (-lt * t).exp();
        let dp = sp - sk;
        let d = (-s.risk_free_rate * t).exp();
        let e = s.expected_positive_exposure[k];
        let en = s.expected_negative_exposure[k];
        let d_dp_e = d * dp * e;
        ci += cva_idio_multiplier * d_dp_e;
        cc += cva_common_multiplier * d_dp_e;
        dva += dva_multiplier * d * dp * en;
        fva += d * sk * dt * (s.funding_borrowing_spread * e - s.funding_lending_spread * en);
        let si = (-li * t).exp();
        indep += independent_cva_multiplier * d * (spi - si) * e;
        sp = sk;
        spi = si;
        prev = t;
    }
    let ctot = ci + cc;
    let indep_bias = ctot - indep;
    let maturity = s.times.last().copied().unwrap_or(T::zero());
    CrepeyBieleckiMarshallOlkinBilateralXvaReport {
        total_first_to_default_intensity: lt,
        kendall_tau_default_correlation: tau,
        simultaneous_default_prob_to_maturity: (l12 / lt) * (T::one() - (-lt * maturity).exp()),
        cva_idiosyncratic: ci,
        cva_common_shock_contagion: cc,
        bilateral_cva_total: ctot,
        bilateral_dva: dva,
        bilateral_fva: fva,
        total_bilateral_xva: ctot - dva + fva,
        independent_copula_cva_bias: indep_bias,
    }
}
#[inline]
pub fn evaluate_crepey_bielecki_brigo_marshall_olkin_xva<T: Real>(
    s: &CrepeyBieleckiMarshallOlkinBilateralXvaSpec<T>,
) -> CrepeyBieleckiMarshallOlkinBilateralXvaReport<T> {
    compute_crepey_bielecki_marshall_olkin_bilateral_xva(s)
}

/// Checked midpoint CTD model. At zero maturity the selected limit is returned;
/// a stochastic switching option need not have a classical time Hessian there.
pub fn try_compute_brigo_pallavicini_ctd_collateral_and_closeout_xva<T: Real>(
    s: &BrigoPallaviciniCtdCollateralXvaSpec<T>,
) -> Result<BrigoPallaviciniCtdCollateralXvaReport<T>, crate::SaCvaErrorV16> {
    use crate::SaCvaErrorV16 as E;
    let values = [
        s.notional_mtm,
        s.maturity,
        s.base_ois_rate,
        s.csa_spread_ccy1,
        s.csa_spread_ccy2,
        s.csa_spread_ccy3,
        s.csa_mean_reversion,
        s.csa_vol_ccy1,
        s.csa_vol_ccy2,
        s.csa_vol_ccy3,
        s.csa_correlation,
        s.cpty_hazard_rate,
        s.cpty_lgd,
        s.own_hazard_rate,
        s.own_lgd,
        s.exposure_volatility,
    ];
    if values.iter().any(|x| !x.all_lanes_finite()) {
        return Err(E::NonFinite("CTD input".into()));
    }
    if [
        s.maturity,
        s.csa_vol_ccy1,
        s.csa_vol_ccy2,
        s.csa_vol_ccy3,
        s.cpty_hazard_rate,
        s.own_hazard_rate,
        s.exposure_volatility,
    ]
    .iter()
    .any(|x| x.val() < 0.0)
        || !(-0.5..=1.0).contains(&s.csa_correlation.val())
        || [s.cpty_lgd, s.own_lgd]
            .iter()
            .any(|x| !(0.0..=1.0).contains(&x.val()))
    {
        return Err(E::InvalidParameter("CTD domain".into()));
    }
    let report = compute_brigo_pallavicini_ctd_collateral_and_closeout_xva(s);
    let outputs = [
        report.single_ccy1_discount_factor,
        report.intrinsic_max_csa_discount_factor,
        report.ctd_stochastic_csa_discount_factor,
        report.ctd_collateral_switch_option_value,
        report.effective_ctd_spread_pickup_bps,
        report.risk_free_closeout_bcva,
        report.replacement_cost_closeout_bcva,
        report.closeout_contagion_spread_impact,
    ];
    if outputs.iter().any(|x| !x.all_lanes_finite()) || outputs[..4].iter().any(|x| x.val() < 0.0) {
        return Err(E::Numerical("CTD output".into()));
    }
    Ok(report)
}
