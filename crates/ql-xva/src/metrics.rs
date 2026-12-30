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
/// Right-endpoint balance-sheet proxy with 10% residual above the threshold.
/// Under fairly priced risky funding, the funding debt adjustment equals the
/// shareholder funding charge after applying the capital offset ([Albanese et
/// al., Eq. 23](https://arxiv.org/pdf/2009.00368#page=12)). MVA is separate.
pub fn compute_albanese_crepey_mpor_and_balance_sheet_xva<T: Real>(
    s: &AlbaneseCrepeyMporBalanceSheetSpec<T>,
) -> AlbaneseCrepeyMporBalanceSheetReport<T> {
    let n = s.exposure_times.len();
    let mut cls = Vec::with_capacity(n);
    let mut sty = Vec::with_capacity(n);
    let mpor = s.mpor_years.max_val(T::zero());
    let mut cva = T::zero();
    let mut scva = T::zero();
    let mut fca_unadj = T::zero();
    let mut fca_sh = T::zero();
    let mut kva = T::zero();
    let mut mva = T::zero();
    let sf = s.bank_lgd * s.bank_hazard_rate;
    let mut prev_t = T::zero();
    let mut survival = T::one();
    for (i, &ti) in s.exposure_times.iter().enumerate() {
        let at = |xs: &[T]| xs.get(i).copied().unwrap_or(T::zero());
        let mark = at(&s.clean_mtm_profile);
        let retained = mark.min_val(s.csa_threshold);
        let mean = retained + (mark - retained) * 0.1;
        let coupon = at(&s.scheduled_cashflows_in_mpor).max_val(T::zero());
        let vol = at(&s.portfolio_vol_profile).abs();
        let exposure = |v| ql_vol::bachelier_price(v, T::zero(), vol, mpor, T::one(), true);
        let classical = exposure(mean);
        let sticky = exposure(mean + coupon);
        cls.push(classical);
        sty.push(sticky);

        let dt = (ti - prev_t).max_val(T::zero());
        let df = (-s.risk_free_rate * ti).exp();
        let loss = s.cpty_lgd * df * default_mass(survival, s.cpty_hazard_rate * dt);
        cva += loss * classical;
        scva += loss * sticky;
        survival = (-s.cpty_hazard_rate * ti).exp();
        prev_t = ti;

        let cap = at(&s.economic_capital_profile);
        let im = at(&s.initial_margin_profile);
        let weight = df * dt;
        fca_unadj += sf * weight * sticky;
        fca_sh += sf * weight * (sticky - cap).max_val(T::zero());
        kva += s.hurdle_rate * weight * cap;
        mva += s.im_funding_spread * weight * im;
    }
    AlbaneseCrepeyMporBalanceSheetReport {
        classical_mpor_epe_profile: cls,
        sticky_mpor_epe_profile: sty,
        classical_mpor_cva: cva,
        sticky_mpor_cva: scva,
        mpor_coupon_spike_cva_amplification: crate::csa_and_wwr::exposure_multiplier(cva, scva)
            - T::one(),
        unadjusted_fca_without_capital_offset: fca_unadj,
        albanese_crepey_shareholder_fca: fca_sh,
        creditor_fda_wealth_transfer: fca_sh,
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

fn clark_max2<T: Real>(mu1: T, v1_sq: T, mu2: T, v2_sq: T, cov: T) -> (T, T, T) {
    let a_sq = (v1_sq - cov) + (v2_sq - cov);
    if a_sq.val() <= 0.0 {
        return if mu1.val() >= mu2.val() {
            (mu1, v1_sq, T::one())
        } else {
            (mu2, v2_sq, T::zero())
        };
    }
    let a = a_sq.sqrt();
    let d = (mu1 - mu2) / a;
    let p1 = d.norm_cdf();
    let p2 = T::one() - p1;
    let pdf = d.norm_pdf();
    let mu = mu1 * p1 + mu2 * p2 + a * pdf;
    let (d1, d2) = (mu1 - mu, mu2 - mu);
    let variance = (d1 * d1 + v1_sq) * p1 + (d2 * d2 + v2_sq) * p2 + (d1 + d2) * a * pdf;
    (mu, variance.max_val(T::zero()), p1)
}

// Integrate each winning region of the three Gaussian spreads. Its probability
// is a bivariate CDF of differences. Gaussian integration by parts adds one
// density term per shared boundary, weighted by the chance of beating the third.
fn collateral_max3<T: Real>(m: [T; 3], v: [T; 3], rho: T, g: T) -> T {
    let best = m[0].max_val(m[1]).max_val(m[2]);
    if g.val() == 0. {
        return best;
    }
    let unit = g.sqrt();
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| v[i].val().total_cmp(&v[j].val()));
    let [lo, mid, hi] = order;
    let scale = v[hi].val();
    let second = v[mid].val();
    let sd = |i: usize, j: usize| ql_math::correlated_difference_std_dev(v[i], v[j], rho);
    if rho.val() == 1. || second == 0. {
        // With one shock the middle line contributes only above the chord
        // joining the two extreme loadings.
        if v[lo].val() == scale {
            return best;
        }
        let step = |i: usize, j: usize| crate::bachelier_pos_mean(m[j] - m[i], unit * sd(i, j));
        let middle = (m[mid].val() - m[lo].val()) * (v[hi].val() - v[lo].val());
        let chord = (m[hi].val() - m[lo].val()) * (v[mid].val() - v[lo].val());
        return m[lo]
            + if middle > chord {
                step(lo, mid) + step(mid, hi)
            } else {
                step(lo, hi)
            };
    }

    // The determinant is common to all three pairs of differences.
    // Expand into nonnegative terms to retain the nearly common-shock limit.
    let q = T::one() - rho;
    let a = (v[hi] / scale) * (v[mid] / second);
    let b = (v[hi] / scale) * (v[lo] / second);
    let c = (v[mid] / scale) * (v[lo] / second);
    let sq = |x: T| x * x;
    let area = q * sq(a + b + c) + (T::one() + rho * 2.) * (sq(a - b) + sq(a - c) + sq(b - c));
    let det = (q * area / 3.).sqrt();
    let widths = [sd(0, 1), sd(1, 2), sd(2, 0)];
    let mut result = best;
    for (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] {
        let (u, w) = (widths[i], widths[k]);
        let x = (m[i] - m[j]) / (unit * u);
        let y = (m[i] - m[k]) / (unit * w);
        let r = q * (v[i] / u) * (v[i] / w) + rho * ((v[i] - v[j]) / u) * ((v[i] - v[k]) / w);
        let (large, small) = if u.val() >= w.val() { (u, w) } else { (w, u) };
        let s = det * (T::from_f64(scale) / large) * (T::from_f64(second) / small);
        let r = if r.val().abs() > 0.5 {
            ((T::one() - s) * (T::one() + s)).sqrt() * r.val().signum()
        } else {
            r
        };
        let p = if x.val().is_finite() && y.val().is_finite() {
            ql_math::scaled_bivariate_normal_cdf(T::zero(), x, y, r, s.val())
        } else {
            ql_math::bivariate_normal_cdf(x, y, r)
        };
        result += (m[i] - best) * p;
        if !x.val().is_finite() {
            continue;
        }
        let z = if r.val().abs() > 0.5 {
            let projected = x * r.val().signum();
            (y - projected) / s + projected * s / (T::one() + r.abs())
        } else {
            (y - r * x) / s
        };
        result += unit * u * x.norm_pdf() * z.norm_cdf();
    }
    result
}

// For larger sets, Clark's moment recursion needs only the probability-
// weighted volatility to carry each covariance to the remaining currencies.
fn collateral_max<T: Real>(spreads: &[T], vols: &[T], rho: T, g: T) -> T {
    let vol = |i| vols.get(i).copied().unwrap_or(T::zero());
    if let &[a, b] = spreads {
        let sd = ql_math::correlated_difference_std_dev(vol(0).abs(), vol(1).abs(), rho) * g.sqrt();
        return if a.val() >= b.val() {
            a + crate::bachelier_pos_mean(b - a, sd)
        } else {
            b + crate::bachelier_pos_mean(a - b, sd)
        };
    }
    if let &[a, b, c] = spreads {
        return collateral_max3([a, b, c], [0, 1, 2].map(|i| vol(i).abs()), rho, g);
    }
    // Applying a deterministic floor twice would approximate max(X,c) as a
    // normal variate that could fall below c again. Keep the first highest floor.
    let fixed = (0..spreads.len())
        .filter(|&i| vol(i).val() == 0.)
        .reduce(|i, j| {
            if spreads[j].val() > spreads[i].val() {
                j
            } else {
                i
            }
        });
    let mut eligible = (0..spreads.len()).filter(|&i| Some(i) == fixed || vol(i).val() != 0.);
    let Some(first) = eligible.next() else {
        return T::zero();
    };
    let mut weighted_vol = vol(first).abs();
    let mut mu = spreads[first];
    let mut var = weighted_vol * weighted_vol * g;
    for i in eligible {
        let v = vol(i).abs();
        let cov = weighted_vol * v * rho * g;
        let (mean, variance, p) = clark_max2(mu, var, spreads[i], v * v * g, cov);
        weighted_vol = weighted_vol * p + v * (T::one() - p);
        mu = mean;
        var = variance;
    }
    mu
}

// The signed normal loss at x equals slope(x) * x + intercept(x).
fn loss_tangent<T: Real>(x: T, sigma: T, cp: T, own: T) -> (T, T) {
    if sigma.val() == 0. {
        return (if x.val() >= 0. { cp } else { own }, T::zero());
    }
    let z = x / sigma;
    let cva = cp * z.norm_cdf();
    let dva = own * (-z).norm_cdf();
    let slope = cva + dva;
    let (side, tail_dominates) = if x.val() > 0. {
        (cp, cva.val() <= dva.val())
    } else {
        (own, dva.val() <= cva.val())
    };
    if tail_dominates && z.val().abs() >= 8. && z.val().is_finite() {
        // The density and probability terms nearly cancel when the tail dominates.
        // Use the scaled normal time value and subtract the same rounded slope.
        let premium = ql_vol::bachelier_price(-x.abs(), T::zero(), sigma, T::one(), cp - own, true);
        return (slope, premium + (side - slope) * x);
    }
    (slope, (cp - own) * sigma * z.norm_pdf())
}

// Solve theta = carried + loss(mark - theta). Each Newton step solves the
// tangent exactly, including the deterministic piecewise-linear limit.
fn replacement_loss<T: Real>(carried: T, mark: T, sigma: T, cp: T, own: T) -> T {
    let mut theta = carried.val();
    for _ in 0..64 {
        let (w, b) = loss_tangent(mark.val() - theta, sigma.val(), cp.val(), own.val());
        let next = (carried.val() + w * mark.val() + b) / (1. + w);
        let scale = next.abs().max(theta.abs()).max(sigma.val());
        if sigma.val() == 0. || (next - theta).abs() <= 16. * f64::EPSILON * scale {
            // At the root the Newton map has zero derivative in theta.
            // Each pass doubles the order of the remaining error.
            let mut result = T::from_f64(next);
            for _ in 0..T::newton_lift_steps().max(1) {
                let (slope, intercept) = loss_tangent(mark - result, sigma, cp, own);
                result = (carried + slope * mark + intercept) / (T::one() + slope);
            }
            return result;
        }
        theta = next;
    }
    T::from_f64(f64::NAN)
}

pub fn compute_brigo_pallavicini_ctd_collateral_and_closeout_xva<T: Real>(
    s: &BrigoPallaviciniCtdCollateralXvaSpec<T>,
) -> BrigoPallaviciniCtdCollateralXvaReport<T> {
    ctd_closeout(s).expect("CTD discount grid is too large")
}

fn ctd_closeout<T: Real>(
    s: &BrigoPallaviciniCtdCollateralXvaSpec<T>,
) -> Result<BrigoPallaviciniCtdCollateralXvaReport<T>, crate::SaCvaErrorV16> {
    let n = s.num_steps.max(1);
    let dt = s.maturity / T::from_f64(n as f64);
    let maxs = s
        .csa_spread_ccy1
        .max_val(s.csa_spread_ccy2)
        .max_val(s.csa_spread_ccy3);
    let d1 = (-(s.base_ois_rate + s.csa_spread_ccy1) * s.maturity).exp();
    let intrinsic = (-(s.base_ois_rate + maxs) * s.maturity).exp();
    if s.maturity.val() == 0.0 {
        let bcva = (s.cpty_hazard_rate * s.cpty_lgd * s.notional_mtm.max_val(T::zero())
            - s.own_hazard_rate * s.own_lgd * (-s.notional_mtm).max_val(T::zero()))
            * s.maturity;
        return Ok(BrigoPallaviciniCtdCollateralXvaReport {
            single_ccy1_discount_factor: d1,
            intrinsic_max_csa_discount_factor: intrinsic,
            ctd_stochastic_csa_discount_factor: intrinsic,
            ctd_collateral_switch_option_value: T::zero(),
            effective_ctd_spread_pickup_bps: T::zero(),
            risk_free_closeout_bcva: bcva,
            replacement_cost_closeout_bcva: bcva,
            closeout_contagion_spread_impact: T::zero(),
        });
    }
    let spreads = [s.csa_spread_ccy1, s.csa_spread_ccy2, s.csa_spread_ccy3];
    let vols = [s.csa_vol_ccy1, s.csa_vol_ccy2, s.csa_vol_ccy3];
    let mut excess = T::zero();
    let mut half_discounts = Vec::new();
    half_discounts
        .try_reserve_exact(n)
        .map_err(|_| crate::SaCvaErrorV16::InvalidDimension)?;
    for k in 0..n {
        let t = T::from_f64(k as f64 + 0.5) * dt;
        let g = crate::cube::hw_variance_factor(s.csa_mean_reversion, t);
        let mu = collateral_max(&spreads, &vols, s.csa_correlation, g);
        excess += (mu - maxs).max_val(T::zero());
        let rate = s.base_ois_rate + mu + s.cpty_hazard_rate + s.own_hazard_rate;
        half_discounts.push((-rate * (dt * 0.5)).exp());
    }
    let stochastic = intrinsic * (-excess * dt).exp();
    let ctd = -intrinsic * (-excess * dt).exp_m1();
    let pickup = excess / n as f64 * 1e4;
    let mut cva = T::zero();
    let mut rep = T::zero();
    for kk in (0..n).rev() {
        let t = T::from_f64(kk as f64 + 0.5) * dt;
        // Each midpoint loss sees half the current interval and every earlier one.
        let half = half_discounts[kk];
        let step_decay = half * half;
        let sig = s.exposure_volatility * t.sqrt();
        let m = s.notional_mtm;
        let scale = half * dt;
        let cp = scale * s.cpty_hazard_rate * s.cpty_lgd;
        let own = scale * s.own_hazard_rate * s.own_lgd;
        let (slope, intercept) = loss_tangent(m, sig, cp, own);
        cva = cva * step_decay + slope * m + intercept;
        rep = replacement_loss(rep * step_decay, m, sig, cp, own);
    }
    Ok(BrigoPallaviciniCtdCollateralXvaReport {
        single_ccy1_discount_factor: d1,
        intrinsic_max_csa_discount_factor: intrinsic,
        ctd_stochastic_csa_discount_factor: stochastic,
        ctd_collateral_switch_option_value: ctd,
        effective_ctd_spread_pickup_bps: pickup,
        risk_free_closeout_bcva: cva,
        replacement_cost_closeout_bcva: rep,
        closeout_contagion_spread_impact: (rep - cva).abs(),
    })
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
/// Gaussian mark allocation with right-endpoint time weights and
/// [Pykhtin–Rosen](https://www.federalreserve.gov/pubs/feds/2010/201010/201010pap.pdf#page=19)
/// Euler contributions. The collateralized fraction funds at the ColVA
/// spread. A costless book with zero stand-alone costs has netting factor one.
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
    use ql_math::sample_moments::OrderedSum;

    // Every date scales both the Gaussian mean and its standard deviation
    // by the same nonnegative profile. Integrate it once in date order.
    let steps = s.num_steps.max(1);
    let rate = s.risk_free_rate + s.cpty_hazard_rate + s.own_hazard_rate;
    let mut profile = T::zero();
    for k in 1..=steps {
        let f = k as f64 / steps as f64;
        let t = s.horizon * f;
        let shape = (t * (1. - 0.5 * f)).max(0.).sqrt();
        profile += (-rate * t).exp() * (s.horizon / steps as f64) * shape;
    }
    let covered = s.collateral_fraction.max_val(T::zero()).min_val(T::one());
    let open = T::one() - covered;
    let wc = profile * open * s.cpty_hazard_rate * s.cpty_lgd;
    let wd = -profile * open * s.own_hazard_rate * s.own_lgd;
    let wf = profile * (open * s.funding_spread + covered * s.colva_spread);

    // Price the smaller tail directly and recover the other by parity.
    // The FVA is linear in the signed mark even at full collateralization.
    let total_charge = |mean: T, sd: T| {
        let (minor, coeff) = if mean.val() >= 0. {
            (-mean, wc)
        } else {
            (mean, -wd)
        };
        let premium = if sd.val() == 0. && mean.val() == 0. {
            minor * 0.5
        } else {
            crate::bachelier_pos_mean(minor, sd)
        };
        (coeff + wf) * mean + (wc + wd) * premium
    };

    let marks: Vec<_> = (0..n)
        .map(|i| s.trade_weights[i] * s.trade_expected_mtms[i])
        .collect();
    let vols: Vec<_> = (0..n)
        .map(|i| s.trade_weights[i] * s.trade_exposure_vols[i])
        .collect();
    let corr = |i: usize, j: usize| {
        s.correlation_matrix
            .get(i)
            .and_then(|row| row.get(j))
            .copied()
            .unwrap_or(T::zero())
    };
    let norm = |skip: usize| {
        crate::sa_cva::quadratic_norm_v16(n, |i| if i == skip { T::zero() } else { vols[i] }, corr)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    };
    let mut sum = OrderedSum::default();
    for &m in &marks {
        sum.add(m);
    }
    let mu = sum.value();
    let sd = norm(n);
    let total = total_charge(mu, sd);
    let mut standalone = OrderedSum::default();
    let mut ac = Vec::with_capacity(n);
    let mut ad = Vec::with_capacity(n);
    let mut af = Vec::with_capacity(n);
    let mut alloc_total = Vec::with_capacity(n);
    let mut inc = Vec::with_capacity(n);

    // Pykhtin–Rosen normal Euler allocations, Eqs. 47–53.
    let long = mu.val() >= 0.;
    let (unit, z, p, premium) = if sd.val() == 0. || mu.val().abs() >= 80. * sd.val() {
        (
            1.,
            T::zero(),
            T::from_f64(if mu.val() == 0. { 0.5 } else { 0. }),
            T::zero(),
        )
    } else {
        let z = if long { -mu / sd } else { mu / sd };
        // Price z Φ(z) + φ(z) in cash units before the density underflows.
        // Split each allocation into that premium and its residual mean.
        let unit = marks
            .iter()
            .chain(&vols)
            .map(|x| x.val().abs())
            .fold(1., f64::max);
        let (premium, p, ..) =
            ql_vol::bachelier_greeks(z, T::zero(), T::one(), T::one(), T::from_f64(unit), true);
        (unit, z, p, premium)
    };
    for i in 0..n {
        let mark = marks[i];
        let vol = vols[i];
        let diag = corr(i, i);
        let unit_sd = if diag.val() > 0. {
            vol.abs() * diag.sqrt()
        } else {
            T::zero()
        };
        standalone.add(total_charge(mark, unit_sd));

        let mut row = T::zero();
        let mut peak = 0_f64;
        for (j, &other) in vols.iter().enumerate() {
            let term = corr(i, j) * other;
            peak = peak.max(term.val().abs());
            row += term;
        }
        if !row.all_lanes_finite() || row.val().abs() < 1e-8 * peak {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.);
            let terms: Vec<_> = (0..n).map(|j| (one, [corr(i, j), vols[j]])).collect();
            row = T::sum_products(&terms);
        }
        let risk = if sd.val() == 0. {
            T::zero()
        } else {
            (vol / unit) * (row / sd)
        };
        let signed = if long { -mark } else { mark };
        let minor = (signed / unit - risk * z) * p + risk * premium;
        let positive = if long { mark + minor } else { minor };
        let negative = if long { minor } else { minor - mark };
        ac.push(wc * positive);
        ad.push(wd * negative);
        af.push(wf * mark);
        let coeff = if long { wc } else { -wd };
        alloc_total.push((coeff + wf) * mark + (wc + wd) * minor);

        // Delete the trade's covariance row and column in normalized units.
        // Re-evaluate the residual norm if the subtraction nearly cancels.
        let mut rest = sum;
        rest.add(-mark);
        let scale = sd.val().max(unit_sd.val());
        let rest_sd = if n == 1 || scale == 0. {
            T::zero()
        } else {
            let v = vol / scale;
            let sigma = sd / scale;
            let variance = sigma * sigma + v * (v * diag - (row / scale) * 2.);
            if variance.val() > 1e-5 && variance.all_lanes_finite() {
                variance.sqrt() * scale
            } else {
                norm(i)
            }
        };
        inc.push(total - total_charge(rest.value(), rest_sd));
    }
    let stand = standalone.value();
    GregoryNettingSetAllocationReport {
        netted_total_xva: total,
        standalone_total_xva: stand,
        netting_benefit: (stand - total).max_val(T::zero()),
        netting_factor: if stand.val() == 0. {
            T::from_f64(f64::from(total.val() == 0.))
        } else {
            total / stand
        },
        euler_allocated_cva: ac,
        euler_allocated_dva: ad,
        euler_allocated_fva: af,
        euler_allocated_total_xva: alloc_total,
        incremental_xva_by_trade: inc,
    }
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
    /// Once the excess over the applicable threshold reaches the minimum
    /// transfer amount, the full excess is called and the threshold remains.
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
/// A positive excess equal to the MTA triggers a call. At zero excess and
/// zero MTA the mark stays active, as no transfer is due.
pub fn collateralized_exposure<T: Real>(mtm: T, threshold_cpty: f64, mta: f64) -> T {
    let e = mtm.max_val(T::zero());
    let threshold = threshold_cpty.max(0.0);
    let excess = e.val() - threshold;
    if excess > 0.0 && excess >= mta.max(0.0) {
        T::from_f64(threshold)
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
    positive_exposure_profile(cube, |values| exposure_mean(values))
}

/// Empirical potential future exposure by simulation time.
pub fn potential_future_exposure<T: Real>(cube: &NpvCube<T>, quantile: f64) -> Vec<f64> {
    let q = quantile.clamp(0.0, 1.0);
    positive_exposure_profile(cube, |values| empirical_quantile(values, q))
}

fn positive_exposure_profile<T: Real>(
    cube: &NpvCube<T>,
    summarize: impl Fn(&mut [f64]) -> f64,
) -> Vec<f64> {
    let mut values = vec![0.0; cube.n_paths];
    let mut profile = Vec::with_capacity(cube.times.len());
    for k in 0..cube.times.len() {
        values.fill(0.0);
        for ns in 0..cube.n_netting_sets {
            for (total, value) in values.iter_mut().zip(cube.time_slice(ns, k)) {
                *total += value.val().max(0.0);
            }
        }
        profile.push(summarize(&mut values));
    }
    profile
}

fn empirical_quantile(samples: &mut [f64], q: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let last = samples.len() - 1;
    let idx = ((q * last as f64).round() as usize).min(last);
    *samples.select_nth_unstable_by(idx, f64::total_cmp).1
}

/// Keep the path-ordered sum while it fits. On overflow, switch once to
/// the running mean and continue with convex updates in half units.
#[derive(Clone, Copy)]
pub(crate) struct ExposureSum<T: Real> {
    value: T,
    count: usize,
    averaging: bool,
}

impl<T: Real> ExposureSum<T> {
    pub(crate) fn new() -> Self {
        Self {
            value: T::zero(),
            count: 0,
            averaging: false,
        }
    }

    pub(crate) fn push(&mut self, x: T) {
        self.count += 1;
        if !self.averaging {
            if (self.value.val() + x.val()).is_finite() {
                let next = self.value + x;
                if next.all_lanes_finite() {
                    self.value = next;
                    return;
                }
            }
            self.value /= T::from_f64((self.count - 1).max(1) as f64);
            self.averaging = true;
        }
        self.value += (x * 0.5 - self.value * 0.5) * (2.0 / self.count as f64);
    }

    pub(crate) fn mean(self) -> T {
        if self.averaging {
            self.value
        } else {
            self.value / T::from_f64(self.count.max(1) as f64)
        }
    }

    /// Average over all paths when zero contributions were skipped.
    pub(crate) fn per_path_with_zeros(self, inv_paths: T) -> T {
        self.per_path(inv_paths, T::from_f64(self.count as f64) * inv_paths)
    }

    /// Average over paths and sum over legal netting sets.
    pub(crate) fn per_path(self, inv_paths: T, sets: T) -> T {
        self.value * if self.averaging { sets } else { inv_paths }
    }
}

pub(crate) fn sum_three<T: Real>(a: T, b: T, c: T) -> T {
    // Keep an unpaid cashflow even when the much larger marks cancel.
    let one = ql_ad::ScaledJetCoeff::from_f64(1.0);
    T::sum_products(&[(one, [a]), (one, [b]), (one, [c])])
}

pub(crate) fn valid_survival_step(time: f64, previous: f64, current: f64) -> bool {
    (0.0..=previous).contains(&current) && (time > 0.0 || current == 1.0)
}

pub(crate) fn valid_survival_curve<T: Real>(times: &[f64], curve: &[T]) -> bool {
    let mut previous = 1.;
    times.len() == curve.len()
        && times.iter().zip(curve).all(|(&time, s)| {
            let valid = s.all_lanes_finite() && valid_survival_step(time, previous, s.val());
            previous = s.val();
            valid
        })
}

pub(crate) fn exposure_mean<T: Real>(values: &[T]) -> T {
    let mut sum = ExposureSum::new();
    for &v in values {
        sum.push(v);
    }
    sum.mean()
}

/// Population standard deviation. Change units before squaring only when
/// the marks could lose their scale in a sum of squares.
pub(crate) fn path_std_dev<T: Real>(
    n: usize,
    mean: T,
    peak: f64,
    min_std: f64,
    get: impl Fn(usize) -> T,
) -> T {
    let scale = if peak > 0.0 && !(1e-135..=1e135).contains(&peak) {
        peak
    } else {
        1.0
    };
    let mut squares = ExposureSum::new();
    for p in 0..n {
        let value = get(p);
        let centered = if scale == 1.0 {
            value - mean
        } else if (value.val() - mean.val()).is_finite() {
            (value - mean) / scale
        } else {
            value / scale - mean / scale
        };
        squares.push(centered * centered);
    }
    let variance = squares.per_path(T::from_f64(1.0 / n as f64), T::one());
    if variance.val() <= (min_std / scale).powi(2) {
        T::zero()
    } else {
        variance.sqrt() * scale
    }
}

fn trapezoidal_epe<T: Real>(times: &[f64], ee: &[T]) -> T {
    let Some(&t_last) = times.last() else {
        return T::zero();
    };
    if t_last <= 0.0 || ee.len() != times.len() {
        return T::zero();
    }
    let segments = times.iter().zip(ee).enumerate().map(|(i, (&t, &end))| {
        let (prev, start) = if i == 0 {
            (0., T::zero())
        } else {
            (times[i - 1], ee[i - 1])
        };
        (t, prev, (t - prev).max(0.0), start, end)
    });
    let integral = segments
        .clone()
        .try_fold(T::zero(), |area, (_, _, dt, a, b)| {
            let half_dt = 0.5 * dt;
            (area.val() + (a.val() + b.val()) * half_dt)
                .is_finite()
                .then(|| area + (a + b) * half_dt)
        });
    if let Some(area) = integral.filter(Real::all_lanes_finite) {
        return area / T::from_f64(t_last);
    }
    // Blend segment midpoints by elapsed time, anchoring on the larger weight.
    let mut mean = T::zero();
    for (t, prev, dt, a, b) in segments {
        if dt > 0.0 {
            let mid = a * 0.5 + b * 0.5;
            mean = if dt <= prev {
                mean + (mid * 0.5 - mean * 0.5) * (2.0 * (dt / t))
            } else {
                mid + (mean * 0.5 - mid * 0.5) * (2.0 * (prev / t))
            };
        }
    }
    mean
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
    let mut pos_vals = vec![T::zero(); cube.n_paths];
    let mut neg_vals = vec![T::zero(); cube.n_paths];
    let mut raw = Vec::with_capacity(cube.n_paths);
    let mut sc0 = T::one();
    let mut sb0 = T::one();
    for k in 0..cube.times.len() {
        // Keep positive and negative exposures separate all the way through
        // aggregation.  Summing signed MTMs first would illegally net two
        // distinct legal netting sets (e.g. +10 and -8 -> +2 instead of +10).
        pos_vals.fill(T::zero());
        neg_vals.fill(T::zero());
        for ns in 0..cube.n_netting_sets {
            let slice = cube.time_slice(ns, k);
            for ((pos, neg), &v) in pos_vals.iter_mut().zip(neg_vals.iter_mut()).zip(slice) {
                let (positive, negative) = split_exposure(v, csa);
                *pos += positive;
                *neg += negative;
            }
        }
        let e = exposure_mean(&pos_vals);
        let n = exposure_mean(&neg_vals);
        raw.clear();
        raw.extend(pos_vals.iter().map(|x| x.val()));
        ee.push(e);
        ene.push(n);
        pfe.push(empirical_quantile(&mut raw, 0.95));
        let prev = if k == 0 { 0. } else { cube.times[k - 1] };
        let t = cube.times[k];
        let df = curve.discount_factor(t);
        let sc = (-hc * t).exp();
        let sb = (-hs * t).exp();
        let dt = t - prev;
        cva += lc * e * df * default_mass(sc0, hc * dt) * sb0;
        dva -= ls * n * df * default_mass(sb0, hs * dt) * sc0;
        fva += fs * (e + n) * df * sc * sb * T::from_f64(dt);
        sc0 = sc;
        sb0 = sb;
    }
    // EPE is a time integral, not an unweighted arithmetic mean.  Include
    // EE(0)=0 and use trapezoidal integration on the supplied irregular grid.
    let epe = trapezoidal_epe(&cube.times, &ee);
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

// Subtracting two rounded survival probabilities loses short-interval defaults.
pub(crate) fn default_mass<T: Real>(survival: T, integrated_hazard: T) -> T {
    -survival * (-integrated_hazard).exp_m1()
}

fn split_exposure<T: Real>(value: T, csa: Option<&CsaSpec>) -> (T, T) {
    match csa {
        Some(c) => (
            collateralized_exposure(value, c.threshold_cpty, c.mta),
            -collateralized_exposure(-value, c.threshold_self, c.mta),
        ),
        None => (value.max_val(T::zero()), value.min_val(T::zero())),
    }
}

fn path_exposure<T: Real>(cube: &NpvCube<T>, k: usize, p: usize, csa: Option<&CsaSpec>) -> (T, T) {
    let mut po = T::zero();
    let mut ne = T::zero();
    for ns in 0..cube.n_netting_sets {
        let (positive, negative) = split_exposure(cube.time_slice(ns, k)[p], csa);
        po += positive;
        ne += negative;
    }
    (po, ne)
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
    let rho = rho_cb.max_val(-T::one()).min_val(T::one());
    let independent = rho.val() == 0. && !rho.has_nonzero_derivative_lanes();
    let quantile = |hazard: T, survival: T| {
        if survival.val() > 0.5 {
            -ql_math::inv_norm_cdf(default_mass(T::one(), hazard))
        } else {
            ql_math::inv_norm_cdf(survival)
        }
    };
    let joint = |x, y| ql_math::bivariate_normal_cdf(x, y, rho);
    // P(lo < X ≤ hi, Y ≤ y). Reflect X when the difference of the
    // survival CDFs loses precision in a high-quantile default tail.
    let strip = |lo: T, hi: T, y: T, before: T, after: T, marginal: T| {
        if y.val() == f64::INFINITY {
            return marginal;
        }
        let direct = before - after;
        if direct.val() < before.val() * 0.05 {
            let upper = ql_math::bivariate_normal_cdf(-lo, y, -rho);
            if upper.val() < before.val() {
                return upper - ql_math::bivariate_normal_cdf(-hi, y, -rho);
            }
        }
        direct
    };
    let mut sc0 = T::one();
    let mut sb0 = T::one();
    let mut xc0 = T::from_f64(f64::INFINITY);
    let mut xb0 = xc0;
    let mut j00 = T::one();
    for k in 0..cube.times.len() {
        let t = cube.times[k];
        let prev = if k == 0 { 0.0 } else { cube.times[k - 1] };
        let dt = (t - prev).max(0.0);
        let mut pos = ExposureSum::new();
        let mut neg = ExposureSum::new();
        vals.clear();
        for p in 0..cube.n_paths {
            let (ep, en) = path_exposure(cube, k, p, csa);
            pos.push(ep);
            neg.push(en);
            vals.push(ep.val());
        }
        let ep = pos.per_path(inv_paths, T::one());
        let en = neg.per_path(inv_paths, T::one());
        ee.push(ep);
        ene.push(en);
        pfe.push(empirical_quantile(&mut vals, 0.95));
        let sc1 = (-hc * t).exp();
        let sb1 = (-hs * t).exp();
        let dc = default_mass(sc0, hc * dt);
        let db = default_mass(sb0, hs * dt);
        let (c_inc, b_inc, j11) = if independent {
            (dc * (sb0 + sb1), db * (sc0 + sc1), sc1 * sb1)
        } else {
            let xc1 = quantile(hc * t, sc1);
            let xb1 = quantile(hs * t, sb1);
            let j10 = joint(xc1, xb0);
            let j01 = joint(xc0, xb1);
            let j11 = joint(xc1, xb1);
            let c = strip(xc1, xc0, xb0, j00, j10, dc) + strip(xc1, xc0, xb1, j01, j11, dc);
            let b = strip(xb1, xb0, xc0, j00, j01, db) + strip(xb1, xb0, xc1, j10, j11, db);
            xc0 = xc1;
            xb0 = xb1;
            j00 = j11;
            (c, b, j11)
        };
        let df = curve.discount_factor(t);
        cva += lc * ep * df * (c_inc.max_val(T::zero()) * 0.5);
        dva -= ls * en * df * (b_inc.max_val(T::zero()) * 0.5);
        fva += fs * (ep + en) * df * j11 * dt;
        sc0 = sc1;
        sb0 = sb1;
    }
    let epe = trapezoidal_epe(&cube.times, &ee);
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

/// Right-endpoint COLVA using Gaussian spread maxima. The per-date mean is
/// analytic for up to three currencies. Larger sets use Clark's sequential
/// moment approximation in the supplied order.
pub fn compute_multicurrency_ctd_colva<T: Real>(
    s: &MultiCurrencyCsaSpec<T>,
) -> MultiCurrencyColvaReport<T> {
    let spreads = &s.eligible_currency_spreads;
    let Some(mx) = spreads.iter().copied().reduce(T::max_val) else {
        return MultiCurrencyColvaReport {
            intrinsic_ctd_colva: T::zero(),
            switch_option_colva: T::zero(),
            total_ctd_colva: T::zero(),
            effective_ctd_spread: T::zero(),
        };
    };
    let rho = s
        .cross_currency_corr
        .max_val(T::from_f64(-1. / (spreads.len().max(2) - 1) as f64))
        .min_val(T::one());
    let mut intr = T::zero();
    let mut sw = T::zero();
    let mut bal = T::zero();
    let mut prev_t = 0.0;
    for (i, &time) in s.payment_times.iter().enumerate() {
        let t = time.max(prev_t);
        let dt = t - prev_t;
        prev_t = t;
        if dt == 0. {
            continue;
        }
        let em = collateral_max(spreads, &s.spread_vols, rho, T::from_f64(t)).max_val(mx);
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
    let eff = if bal.val() == 0. {
        T::zero()
    } else {
        total / bal
    };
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
    /// Signed, undiscounted marks from the bank's perspective.
    pub base_mtm: Vec<T>,
    pub stressed_mtm: Vec<T>,
    pub sovereign_hazard_rate: T,
    pub counterparty_hazard_rate: T,
    pub crisis_prob_threshold: T,
    /// Ratio of conditional to unconditional sovereign default probability.
    /// This can exceed one. The conditional probability is capped at one.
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

/// [Turlakov (2012), Eqs. 3–4](https://arxiv.org/pdf/1208.5382#page=4).
/// The funding requirement is posted collateral (−MtM), so a liability
/// incurs a positive charge. Both legs use right-endpoint discounting.
pub fn compute_turlakov_wwr_cva_fva<T: Real>(s: &TurlakovWwrSpec<T>) -> TurlakovWwrReport<T> {
    let n = s.times.len().min(s.base_epe.len());
    let mut wc = T::zero();
    let mut bc = T::zero();
    let mut wf = T::zero();
    let mut bf = T::zero();
    let mut prev_t = 0.0;
    let threshold = s.crisis_prob_threshold;
    let lambda = s.coupling_lambda.max_val(T::zero());
    let mut surv_prev = T::one();

    for i in 0..n {
        let t = s.times[i].max(prev_t);
        let dt = t - prev_t;
        let ps = default_mass(T::one(), s.sovereign_hazard_rate * t).max_val(T::zero());
        let conditional = (lambda * ps).min_val(T::one());
        // 1 − tanh(P/P*) in the tail where tanh itself rounds to one.
        let w_stress = if threshold.val() > 0. {
            let tail = (-ps * 2. / threshold).exp();
            conditional * tail * 2. / (T::one() + tail)
        } else {
            T::zero()
        };

        let base_e = s.base_epe[i];
        let stress_e = s.stressed_epe.get(i).copied().unwrap_or(base_e);
        let eff_epe = base_e * (T::one() - w_stress) + stress_e * w_stress;

        let df = (-s.discount_rate * t).exp();
        let surv_curr = (-s.counterparty_hazard_rate * t).exp();
        let dpd = default_mass(surv_prev, s.counterparty_hazard_rate * dt).max_val(T::zero());

        bc += s.lgd * dpd * df * base_e;
        wc += s.lgd * dpd * df * eff_epe;

        let mt = s.base_mtm.get(i).copied().unwrap_or(T::zero());
        let sm = s.stressed_mtm.get(i).copied().unwrap_or(mt);
        let base_fund = mt * s.base_funding_spread;
        let stress_fund = sm * s.stressed_funding_spread;
        let eff_fund = base_fund * (T::one() - w_stress) + stress_fund * w_stress;

        bf -= base_fund * df * dt;
        wf -= eff_fund * df * dt;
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

/// Right-endpoint KVA with an already computed counterparty risk weight.
/// Required capital is EAD × risk weight × capital ratio.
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
        let mut ee = ExposureSum::new();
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
            ee.push(pos);
        }
        let addon = add_on_profile
            .and_then(|x| x.get(k).copied())
            .unwrap_or(T::zero());
        let ead = T::from_f64(1.4) * (ee.mean() + addon);
        let capital = cpty_risk_weight * capital_ratio * ead;
        kva += hurdle_rate * curve.discount_factor(t) * (-(hc + hs) * t).exp() * capital * dt;
    }
    kva
}

// Choose a common integrated hazard u so the survival-weighted average
// of exp(-u * beta) equals exp(-h). The slowest path bounds the root.
fn calibrated_wwr_hazard<T: Real>(survival: &[T], beta: &[T], h: T) -> T {
    let peak = survival.iter().map(|s| s.val()).fold(0., f64::max);
    if peak == 0.0 {
        return T::zero();
    }
    let min_beta = beta.iter().map(|b| b.val()).fold(f64::INFINITY, f64::min);
    // Both factors are common to the residual and its derivatives. Keep
    // the slope representable even when two successive survivals underflow.
    let scale = peak.max(f64::MIN_POSITIVE).recip();
    let shift = if h.val() < 0.5 { 0. } else { h.val() * 0.5 };
    let shifted_exp = |x: T| {
        if shift == 0. {
            x.exp_m1()
        } else {
            (x + shift).exp()
        }
    };
    let target = shifted_exp(-h);
    ql_math::brent_solve_ad_analytic(
        |u| {
            survival.iter().zip(beta).fold(T::zero(), |sum, (&s, &b)| {
                sum + (s * scale) * (target - shifted_exp(-u * b))
            })
        },
        |u| {
            let mut first = T::zero();
            let mut second = 0.0;
            for (&s, &b) in survival.iter().zip(beta) {
                let slope = (s * scale) * b * (-b * u + shift).exp();
                first += slope;
                second -= slope.val() * b.val();
            }
            (first, second)
        },
        0.0,
        (h.val() / min_beta).next_up(),
        0.0,
        160,
    )
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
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
    if wwr_sensitivity.val() == 0.0 && !wwr_sensitivity.has_nonzero_derivative_lanes() {
        return compute_xva(cube, curve, csa, hc, lc, hs, ls, fs);
    }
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
    let mut raw = Vec::with_capacity(cube.n_paths);
    let mut sb_prev = T::one();
    for k in 0..cube.times.len() {
        let t = cube.times[k];
        let prev = if k == 0 { 0.0 } else { cube.times[k - 1] };
        let dt = (t - prev).max(0.0);
        pos.clear();
        neg.clear();
        for p in 0..cube.n_paths {
            let (po, ne) = path_exposure(cube, k, p, csa);
            pos.push(po);
            neg.push(ne);
        }
        let e = exposure_mean(&pos);
        beta.clear();
        for x in &pos {
            let z = (wwr_sensitivity * (*x - e))
                .max_val(T::from_f64(-20.0))
                .min_val(T::from_f64(20.0));
            beta.push(z.exp());
        }
        let n = exposure_mean(&neg);
        raw.clear();
        raw.extend(pos.iter().map(|x| x.val()));
        ee.push(e);
        ene.push(n);
        pfe.push(empirical_quantile(&mut raw, 0.95));
        let df = curve.discount_factor(t);
        let sb = (-hs * t).exp();
        let dsb = default_mass(sb_prev, hs * dt);
        let h = hc * dt;
        let exhausted = (-h.val()).exp() == 0.0;
        let u = if exhausted {
            T::zero()
        } else {
            calibrated_wwr_hazard(&sc_prev, &beta, h)
        };
        let mut cva_step = ExposureSum::new();
        let mut dva_step = ExposureSum::new();
        let mut fva_step = ExposureSum::new();
        for p in 0..cube.n_paths {
            let prior = sc_prev[p];
            let hazard = u * beta[p];
            let loss = if exhausted {
                prior
            } else {
                default_mass(prior, hazard)
            };
            sc_prev[p] = if exhausted {
                T::zero()
            } else {
                prior * (-hazard).exp()
            };
            cva_step.push(pos[p] * loss);
            dva_step.push(neg[p] * dsb * prior);
            fva_step.push((pos[p] + neg[p]) * sc_prev[p]);
        }
        cva += lc * df * sb_prev * cva_step.mean();
        dva -= ls * df * dva_step.mean();
        fva += fs * df * sb * fva_step.mean() * dt;
        sb_prev = sb;
    }
    let epe = trapezoidal_epe(&cube.times, &ee);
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
impl<T: Real> BilateralXvaReport<T> {
    pub(crate) fn zero() -> Self {
        Self {
            cva: T::zero(),
            dva: T::zero(),
            fca: T::zero(),
            fba: T::zero(),
            colva: T::zero(),
            total_xva: T::zero(),
            fixed_point_iterations: 0,
        }
    }

    pub(crate) fn accumulate(&mut self, step: &Self) {
        self.cva += step.cva;
        self.dva += step.dva;
        self.fca += step.fca;
        self.fba += step.fba;
        self.colva += step.colva;
        self.fixed_point_iterations += step.fixed_point_iterations;
    }

    pub(crate) fn finish(mut self) -> Self {
        self.total_xva = self.cva - self.dva + self.fca - self.fba + self.colva;
        self
    }

    pub(crate) fn finite(&self) -> bool {
        [
            self.cva,
            self.dva,
            self.fca,
            self.fba,
            self.colva,
            self.total_xva,
        ]
        .iter()
        .all(Real::all_lanes_finite)
    }
}

/// Return both the unsecured exposure and settled collateral. Keep the
/// threshold itself when V and C are too close to recover it by subtraction.
pub(crate) fn split_csa<T: Real>(v: T, csa: Option<&CsaTerms<T>>) -> (T, T) {
    let Some(&CsaTerms {
        collateral,
        threshold,
    }) = csa
    else {
        return (v, T::zero());
    };
    let gap = v.val() - collateral.val();
    let h = threshold.val();
    if h < 0.0 || (gap == 0.0 && h == 0.0) {
        // Preserve the two active max branches at the double tie.
        let x = collateral + (v - collateral - threshold).max_val(T::zero())
            - (-v + collateral - threshold).max_val(T::zero());
        (v - x, x)
    } else if gap >= h {
        (threshold, v - threshold)
    } else if gap <= -h {
        (-threshold, v + threshold)
    } else {
        (v - collateral, collateral)
    }
}

pub(crate) struct StepXvaWeights<T: Real> {
    pub(crate) dt: f64,
    df: T,
    pub(crate) cva_mult: T,
    pub(crate) dva_mult: T,
    pub(crate) fca_mult: T,
    pub(crate) fba_mult: T,
    pub(crate) col_scale: T,
}

pub(crate) struct CloseoutStep<T: Real> {
    pub(crate) report: BilateralXvaReport<T>,
    pub(crate) epe: T,
    pub(crate) ene: T,
    pub(crate) shift: T,
    pub(crate) converged: bool,
}

impl<T: Real> StepXvaWeights<T> {
    pub(crate) fn new(
        times: &[f64],
        k: usize,
        df: T,
        cpty: &[T],
        own: &[T],
        spec: &BilateralFundingSpec<T>,
    ) -> Self {
        let dt = times[k] - if k == 0 { 0.0 } else { times[k - 1] };
        let survival = |s: &[T]| {
            let prev = k
                .checked_sub(1)
                .and_then(|i| s.get(i))
                .copied()
                .unwrap_or(T::one());
            (prev, s.get(k).copied().unwrap_or(prev))
        };
        let (sc0, sc) = survival(cpty);
        let (sb0, sb) = survival(own);
        let col_scale = df * sc * sb * T::from_f64(dt.max(0.0));
        Self {
            dt,
            df,
            cva_mult: spec.lgd_counterparty * df * sb0 * (sc0 - sc),
            dva_mult: spec.lgd_own * df * sc0 * (sb0 - sb),
            fca_mult: spec.funding_borrow_spread * col_scale,
            fba_mult: spec.funding_lend_spread * col_scale,
            col_scale,
        }
    }

    pub(crate) fn charges(&self, epe: T, ene: T, colva: T) -> BilateralXvaReport<T> {
        if self.dt <= 0.0 {
            return BilateralXvaReport::zero();
        }
        BilateralXvaReport {
            cva: self.cva_mult * epe,
            dva: self.dva_mult * ene,
            fca: self.fca_mult * epe,
            fba: self.fba_mult * ene,
            colva,
            total_xva: T::zero(),
            fixed_point_iterations: 0,
        }
        .finish()
    }

    /// Semismooth Newton on u = (continuation + charges(V - C - u)) / DF.
    /// Deflated CAM exposures already include the numeraire, so their DF is one.
    pub(crate) fn solve(
        &self,
        paths: &[T],
        continuation: T,
        colva: T,
        close_out: XvaCloseOutConvention,
        mean: impl Fn(ExposureSum<T>) -> T,
        active_zero: bool,
    ) -> CloseoutStep<T> {
        let replacement = close_out == XvaCloseOutConvention::Replacement && self.dt > 0.0;
        // Only the unchecked compatibility API admits a nonpositive DF.
        let df = if self.df.val() > 0.0 {
            self.df
        } else {
            T::from_f64(1e-12)
        };
        let mut shift = if replacement {
            continuation / df
        } else {
            T::zero()
        };
        let mut primal_converged = false;
        let mut iterations = 0;
        loop {
            let mut positive = ExposureSum::new();
            let mut negative = ExposureSum::new();
            let (mut n_pos, mut n_neg) = (0, 0);
            for &value in paths {
                let exposure = value - shift;
                if !exposure.all_lanes_finite() {
                    // max_val can mask a NaN, including on an inactive side.
                    positive.push(exposure);
                    break;
                }
                if exposure.val() > 0.0 {
                    n_pos += 1;
                } else if exposure.val() < 0.0 {
                    n_neg += 1;
                }
                // The allocation API assigns neither side at zero. The bilateral
                // and CAM APIs retain both active max derivatives at the tie.
                if !active_zero && exposure.val() == 0.0 {
                    positive.push(T::zero());
                    negative.push(T::zero());
                } else {
                    positive.push(exposure.max_val(T::zero()));
                    negative.push((-exposure).max_val(T::zero()));
                }
            }
            let epe = mean(positive);
            let ene = mean(negative);
            let mut report = self.charges(epe, ene, colva);
            let mut converged = !replacement;
            if replacement {
                iterations += 1;
                report.fixed_point_iterations = iterations;
                let next = (continuation + report.total_xva) / df;
                let count = paths.len() as f64;
                let scale = T::from_f64(count) * df;
                let mut slope = ((self.cva_mult + self.fca_mult) * T::from_f64(n_pos as f64)
                    + (self.dva_mult + self.fba_mult) * T::from_f64(n_neg as f64))
                    / scale;
                if !scale.all_lanes_finite() || !slope.all_lanes_finite() {
                    slope = (self.cva_mult / df + self.fca_mult / df) * (n_pos as f64 / count)
                        + (self.dva_mult / df + self.fba_mult / df) * (n_neg as f64 / count);
                }
                let denom = T::one() + slope;
                let newton = denom.val().is_finite() && denom.val().abs() > 1e-12;
                let trial = if newton {
                    shift - (shift - next) / denom
                } else {
                    next
                };
                let scale = shift.val().abs().max(next.val().abs());
                let largest_leg = [
                    continuation,
                    report.cva,
                    report.dva,
                    report.fca,
                    report.fba,
                    colva,
                ]
                .iter()
                .map(|x| x.val().abs())
                .fold(0.0, f64::max);
                let tol = scale * 1e-12 + (8.0 * f64::EPSILON * largest_leg) / df.val();
                let done = newton
                    && trial.all_lanes_finite()
                    && next.all_lanes_finite()
                    && (next.val() - shift.val()).abs() <= tol
                    && (trial.val() - shift.val()).abs() <= tol;
                // Re-evaluate the active branch after the Newton correction,
                // even at a zero primal residual, for first and second derivatives.
                converged = done
                    && (primal_converged
                        || !(shift.has_nonzero_derivative_lanes()
                            || trial.has_nonzero_derivative_lanes()
                            || next.has_nonzero_derivative_lanes()));
                if !converged && iterations < 32 && trial.all_lanes_finite() {
                    primal_converged = done;
                    shift = trial;
                    continue;
                }
            }
            // Return the shift at which these exact charges were evaluated.
            return CloseoutStep {
                report,
                epe,
                ene,
                shift,
                converged,
            };
        }
    }
}

pub fn compute_bilateral_xva<T: Real>(
    cube: &NpvCube<T>,
    csa: Option<&CsaTerms<T>>,
    ois_dfs: &[T],
    cpty_survival: &[T],
    own_survival: &[T],
    spec: &BilateralFundingSpec<T>,
) -> BilateralXvaReport<T> {
    let mut total = BilateralXvaReport::zero();
    if cube.n_netting_sets == 0 || cube.n_paths == 0 || cube.times.is_empty() {
        return total;
    }
    let weights: Vec<_> = (0..cube.times.len())
        .rev()
        .map(|k| {
            let df = ois_dfs.get(k).copied().unwrap_or(T::one());
            (
                k,
                StepXvaWeights::new(&cube.times, k, df, cpty_survival, own_survival, spec),
            )
        })
        .collect();
    let mut net = vec![T::zero(); cube.n_paths];
    for ns in 0..cube.n_netting_sets {
        let mut report = BilateralXvaReport::zero();
        let mut continuation = T::zero();
        for (k, w) in &weights {
            if w.dt <= 0.0 {
                continue;
            }
            let values = cube.time_slice(ns, *k);
            let mut col_pos = ExposureSum::new();
            let mut col_neg = ExposureSum::new();
            let paths = if csa.is_some() {
                for (e, &v) in net.iter_mut().zip(values) {
                    let (exposure, x) = split_csa(v, csa);
                    *e = exposure;
                    col_pos.push(x.max_val(T::zero()));
                    col_neg.push((-x).max_val(T::zero()));
                }
                &net[..]
            } else {
                values
            };
            let co = (spec.collateral_pay_spread * col_pos.mean()
                + spec.collateral_rec_spread * col_neg.mean())
                * w.col_scale;
            let step = w.solve(
                paths,
                continuation,
                co,
                spec.close_out,
                ExposureSum::mean,
                true,
            );
            continuation += step.report.total_xva;
            report.accumulate(&step.report);
        }
        total.accumulate(&report);
    }
    total.finish()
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
        let left = j.checked_sub(1);
        let start = left.map_or(0.0, |i| cube.times[i]);
        let width = cube.times[j] - start;
        let alpha = if width > 0.0 {
            ((lag - start) / width).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let cf = period_cashflows
            .and_then(|c| c.get(k))
            .copied()
            .unwrap_or_else(T::zero)
            * s.unpaid_cashflow_weight;
        for ns in 0..cube.n_netting_sets {
            let right = cube.time_slice(ns, j);
            let before = left.map(|i| cube.time_slice(ns, i));
            for (p, &v) in cube.time_slice(ns, k).iter().enumerate() {
                let lagged = before.map_or_else(T::zero, |slice| slice[p] * (1.0 - alpha))
                    + right[p] * alpha;
                let residual = s.csa.collateralized_exposure(lagged);
                let exposure = if s.mpor_years <= 0.0 {
                    residual + cf
                } else if lagged.val() == residual.val() {
                    v + cf
                } else {
                    // Carry the unsecured threshold and unpaid coupon separately
                    // so neither disappears against the two large marks.
                    let mut sum = ql_math::sample_moments::OrderedSum::default();
                    for cash in [v, cf, -lagged, residual] {
                        sum.add(cash);
                    }
                    sum.value()
                };
                adj.set(ns, k, p, exposure);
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
    let ns = netting_set_idx.min(cube.n_netting_sets - 1);
    let mut profile = Vec::with_capacity(cube.times.len());
    for k in 0..cube.times.len() {
        let mut exposure = ExposureSum::new();
        for &v in cube.time_slice(ns, k) {
            let x = csa.map_or(v, |c| c.collateralized_exposure(v));
            exposure.push(x.max_val(T::zero()));
        }
        profile.push(exposure.mean());
    }
    // A common binary unit cancels out of the fair spread. Restore cash
    // units only after applying the running spread to the annuity.
    let peak = profile.iter().map(|e| e.val()).fold(0., f64::max);
    let unit = if peak == 0. {
        1.
    } else {
        2_f64.powi((peak.log2() as i32).clamp(-1022, 1022))
    };
    let mut prot = T::zero();
    let mut annuity = T::zero();
    let mut prev = T::one();
    for (k, (&t, exposure)) in cube.times.iter().zip(profile).enumerate() {
        let e = exposure * unit.recip();
        let q = (-hazard_rate * T::from_f64(t)).exp();
        let df = curve.discount_factor(t);
        let dt = if k == 0 { t } else { t - cube.times[k - 1] };
        prot += df * loss_given_default * e * default_mass(prev, hazard_rate * dt);
        annuity += df * e * ((prev + q) * 0.5) * dt;
        prev = q;
    }
    let premium = annuity * running_spread;
    let fair = if annuity.val() != 0.0 {
        prot / annuity
    } else {
        T::zero()
    };
    (prot * unit, premium * unit, fair)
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
    if NpvCube::<T>::data_len(cube.n_netting_sets, cube.times.len(), cube.n_paths)
        != Some(cube.data.len())
        || !crate::cube::valid_exposure_times(&cube.times)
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
    ql_ad::TapeScope::rollback_on_err(|| {
        let (prot, premium, fair) = price_contingent_cds(
            cube,
            netting_set_idx,
            csa,
            curve,
            hazard_rate,
            loss_given_default,
            running_spread,
        );
        if ![prot, premium, fair].iter().all(|x| x.all_lanes_finite()) {
            return Err(ContingentCdsError::NonFiniteInput(
                "contingent CDS output".into(),
            ));
        }
        Ok((prot, premium, fair))
    })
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

/// Brigo & Vrins (2018), [§§5.2–5.3 and 6.1](https://arxiv.org/pdf/1611.02877#page=10).
/// Use the expected CIR state for the drift adjustment and four-point
/// Gauss–Legendre quadrature. The swap proxy matures half a year after the
/// last exposure date, with a minimum maturity of one year.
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
    let t_max = spec.times[..n].last().map_or(1., |&t| (t + 0.5).max(1.));
    let mut wwm_cva = T::zero();
    let mut ind_cva = T::zero();
    let mut surv_probs = Vec::with_capacity(n);
    let mut drift_shifts = Vec::with_capacity(n);
    let mut wwm_epe = Vec::with_capacity(n);
    let mut prev_hazard = T::zero();
    let mut prev_g = T::one();
    let kappa_theta = spec.cir_kappa * spec.cir_theta;
    let rho_nu_sig = spec.wwr_correlation * spec.exposure_vol_nu * spec.cir_vol;
    let coefficients = |tau| {
        ql_math::cir_riccati(spec.cir_kappa, spec.cir_vol, T::from_f64(tau)).unwrap_or_else(|_| {
            let nan = T::from_f64(f64::NAN);
            ql_math::CirRiccati {
                b: nan,
                integral: nan,
                b_prime: nan,
            }
        })
    };
    for (&time, &mu) in spec.times.iter().zip(&spec.base_mtm_profile) {
        let t = time.max(0.);
        let q = coefficients(t);
        let hazard = spec.y0 * q.b + kappa_theta * q.integral + spec.intensity_shift_psi * t;
        let dg = default_mass(prev_g, hazard - prev_hazard).max_val(T::zero());
        prev_g = (-hazard).exp();
        prev_hazard = hazard;
        let mut shift = T::zero();
        if t > 0. && (rho_nu_sig.val() != 0. || rho_nu_sig.has_nonzero_derivative_lanes()) {
            let half = 0.5 * t;
            for (x, w) in GL4_X.into_iter().zip(GL4_W) {
                let u = half + half * x;
                let q = coefficients(t - u);
                // Only the latent state diffuses. The deterministic shift enters
                // the conditional forward intensity, i.e. −∂_t log P(u, t).
                let ku = -spec.cir_kappa * u;
                let y = spec.y0 * ku.exp() - spec.cir_theta * ku.exp_m1();
                let forward = q.b_prime * y + kappa_theta * q.b + spec.intensity_shift_psi;
                if y.val() == 0. || forward.val() == 0. {
                    continue;
                }
                let drift = rho_nu_sig * y.sqrt() * (q.b_prime / forward - q.b);
                let pull = if spec.is_brownian_bridge_swap {
                    (t_max - t) / (t_max - u)
                } else {
                    1.
                };
                shift += drift * (pull * half * w);
            }
        }
        let variance_time = if spec.is_brownian_bridge_swap {
            t * ((t_max - t) / t_max)
        } else {
            t
        };
        let width = spec.exposure_vol_nu * variance_time.sqrt();
        let epe_ind = crate::bachelier_pos_mean(mu, width);
        let epe_w = crate::bachelier_pos_mean(mu + shift, width);
        let weight = spec.lgd * (-spec.discount_rate * t).exp() * dg;
        ind_cva += weight * epe_ind;
        wwm_cva += weight * epe_w;

        surv_probs.push(prev_g);
        drift_shifts.push(shift);
        wwm_epe.push(epe_w);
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

/// Frozen-mark exponential-Euler proxy for [Bichuch, Capponi & Sturm,
/// Thm. 4.10 and Prop. 5.3](https://arxiv.org/pdf/1608.02690#page=23).
/// The stock adjustment differentiates Eq. 42 against the signed clean
/// delta. On negative claims this gives a minus sign where Eq. 43 prints a
/// plus. At a zero mark the two limiting slopes have equal weight.
pub fn compute_bichuch_capponi_sturm_xva_band<T: Real>(
    s: &AsymmetricRateXvaBandSpec<T>,
) -> AsymmetricRateXvaBandReport<T> {
    use crate::csa_and_wwr::annuity;
    let t_mat = s.maturity.max(0.);
    let n_steps = s.num_steps.max(4);
    let dt = T::from_f64(t_mat / n_steps as f64);
    let v_hat = s.clean_claim_value;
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

    // Equations 34 and 35. A positive default intensity is a strict condition.
    let yield_min = mu_i.val().min(mu_c.val());
    let rates_valid = rr_plus.val() <= rf_plus.val()
        && rf_plus.val() <= rr_minus.val()
        && rf_plus.val() <= rf_minus.val()
        && rf_plus.val().max(s.dividend_discount_rate.val()) < yield_min
        && rc_plus.val().max(rc_minus.val()) <= rf_minus.val()
        && rf_minus.val() <= yield_min;

    let rf_mid = rf_plus * 0.5 + rf_minus * 0.5;
    let rr_mid = rr_plus * 0.5 + rr_minus * 0.5;
    let rc_mid = rc_plus * 0.5 + rc_minus * 0.5;
    let rate_diff = (mu_i - rf_mid) + (mu_c - rr_mid);
    let a_factor = annuity(rate_diff, T::from_f64(t_mat));
    let unsecured = one_m_alpha * v_hat;
    let (own, cpty) = if v_hat.val() > 0. {
        (1., 0.)
    } else if v_hat.val() < 0. {
        (0., 1.)
    } else {
        (0.5, 0.5)
    };
    let own_loss = s.own_lgd * own;
    let cpty_loss = s.cpty_lgd * cpty;
    let slope = rr_mid - rf_mid + alpha * (rf_mid - rc_mid)
        - one_m_alpha * ((mu_c - rf_mid) * cpty_loss + (mu_i - rf_mid) * own_loss);
    let sym_flow = slope * v_hat;
    let sym_xva = a_factor * sym_flow;
    let xi_stock = a_factor * slope * s.clean_delta_notional;
    let xi_own_bond = (sym_xva + own_loss * unsecured) / (-mu_i * t_mat).exp();
    let xi_cpty_bond = (sym_xva + cpty_loss * unsecured) / (-mu_c * t_mat).exp();

    let rf_gap = (rf_minus - rf_plus).max_val(T::zero()) * 0.5;
    let rr_gap = (rr_minus - rr_plus).max_val(T::zero()) * 0.5;
    let rc_gap = (rc_minus - rc_plus).max_val(T::zero()) * 0.5;
    // The hedge is already a delta notional, including at zero asset vol.
    let base_asym = rr_gap * s.clean_delta_notional.abs() + rc_gap * (alpha * v_hat).abs();
    let theta = (T::one() - own_loss - cpty_loss) * unsecured;
    let decay = (-rate_diff * dt).exp();
    let step = annuity(rate_diff, dt);
    let advance = |u: T, side: f64| {
        let base = u * decay + (sym_flow + base_asym * side) * step;
        let q = rf_gap * step * side;
        // Solve x = base + q |theta − x|. Under contraction the sign of
        // theta − base selects the branch, including its implicit risk.
        if q.val().abs() < 1. {
            let gap = theta - base;
            let slope = if gap.val() >= 0. { q } else { -q };
            base + gap * (slope / (T::one() + slope))
        } else {
            // Preserve the bounded legacy trial on a noncontractive step.
            (0..6).fold(u, |trial, _| base + q * (theta - trial).abs())
        }
    };
    let mut u_plus = T::zero();
    let mut u_minus = T::zero();
    for _ in 0..n_steps {
        u_plus = advance(u_plus, 1.);
        u_minus = advance(u_minus, -1.);
    }

    let no_arbitrage_satisfied = rates_valid && u_minus.val() <= u_plus.val();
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
    let lt = lb + lc + l12;
    let li = lt + l12;
    let cva_idio_multiplier = (T::one() - s.recovery_counterparty) * lc;
    let cva_common_multiplier = (T::one() - s.recovery_counterparty_simultaneous)
        * l12
        * (T::one() + s.gap_exposure_multiplier);
    let dva_multiplier = (T::one() - s.recovery_institution) * (lb + l12);
    let independent_cva_multiplier = (T::one() - s.recovery_counterparty) * (lc + l12);
    let tau = if lt.val() == 0. { T::zero() } else { l12 / lt };
    let mut ci = T::zero();
    let mut cc = T::zero();
    let mut dva = T::zero();
    let mut fva = T::zero();
    let mut indep = T::zero();
    let mut prev = T::zero();
    let n = s
        .times
        .len()
        .min(s.expected_positive_exposure.len())
        .min(s.expected_negative_exposure.len());
    for k in 0..n {
        let t = s.times[k];
        let dt = (t - prev).max_val(T::zero());
        let sk = (-lt * t).exp();
        // Integrate competing default densities without dividing by the total intensity.
        let mass = |rate: T| (-rate * prev).exp() * crate::csa_and_wwr::annuity(rate, dt);
        let dp = mass(lt);
        let d = (-s.risk_free_rate * t).exp();
        let e = s.expected_positive_exposure[k];
        let en = s.expected_negative_exposure[k];
        let d_dp_e = d * dp * e;
        ci += cva_idio_multiplier * d_dp_e;
        cc += cva_common_multiplier * d_dp_e;
        dva += dva_multiplier * d * dp * en;
        fva += d * sk * dt * (s.funding_borrowing_spread * e - s.funding_lending_spread * en);
        indep += independent_cva_multiplier * d * mass(li) * e;
        prev = t;
    }
    let ctot = ci + cc;
    let indep_bias = ctot - indep;
    let maturity = s.times.last().copied().unwrap_or(T::zero());
    CrepeyBieleckiMarshallOlkinBilateralXvaReport {
        total_first_to_default_intensity: lt,
        kendall_tau_default_correlation: tau,
        simultaneous_default_prob_to_maturity: l12 * crate::csa_and_wwr::annuity(lt, maturity),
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
    ql_ad::TapeScope::rollback_on_err(|| {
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
        let report = ctd_closeout(s)?;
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
        if outputs.iter().any(|x| !x.all_lanes_finite())
            || outputs[..4].iter().any(|x| x.val() < 0.0)
        {
            return Err(E::Numerical("CTD output".into()));
        }
        Ok(report)
    })
}
