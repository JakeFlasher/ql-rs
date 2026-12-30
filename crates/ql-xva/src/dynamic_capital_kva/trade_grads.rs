//! Optional Jarrow–Yildirim (`InfJy`) Overlay, Option Forward Observables, Analytical
//! Trade State Gradients (`<T: Real>` and `TapeVar8`), and CVA Differential Labels `(Y, Z, CS)`.

mod cashflows;
pub(super) use cashflows::gap_gradients;

use super::*;
use crate::cam_amc_cube::XccyLegKind;
use crate::cg_xva_extensions::{CdsHazard, TradePrecompEntry};
use crate::cg_xva_simd_aad::{SimdPricingCtx, lift_fx_option, needs_scalar_black};
use ql_ad::{Real, TapeVar8};
use ql_curves::{YieldTermStructure, ZeroCurve};
use ql_math::sample_moments::OrderedSum;
use ql_math::scaled_math::forward_gap;
use ql_mc::PhiloxRng;
use ql_models::{CrossAssetModel, InfJyComponent, IrLgm1fParametrization};

// ===========================================================================
// 1. Optional Jarrow–Yildirim (`InfJy`) 2-Factor Inflation Overlay
// ===========================================================================

struct JyPayment<T> {
    trade: usize,
    time: f64,
    real_h: f64,
    cash: T,
    inflation_leg: T,
}

pub(crate) struct InfJyPathSim<T: Real> {
    pub(super) initial_inflation_delta: T,
    payments: Vec<Vec<JyPayment<T>>>,
    pub(crate) t0_per_trade: Vec<T>,
    pub(crate) v_all: Vec<T>,
    pub(crate) cf_all: Vec<T>,
    pub(crate) cf_date_all: Vec<T>,
    pub(crate) v_tr: Vec<T>,
    pub(crate) cf_tr: Vec<T>,
    pub(crate) cf_date_tr: Vec<T>,
    /// Local nominal IR state derivative `dV / dz_0` across `(m, p)`.
    pub(crate) dv_dz0_all: Vec<T>,
    pub(crate) dv_dz0_tr: Vec<T>,
    /// Local real-rate sensitivity `-dV / dz_r = (H_r(T) - H_r(t_k)) * N * sgn * cpi_leg` across `(m, p)`.
    pub(crate) dv_dzr_neg_all: Vec<T>,
    pub(crate) dv_dzr_neg_tr: Vec<T>,
    /// Local log-CPI sensitivity `dV / dy_I = N * sgn * cpi_leg` across `(m, p)`.
    pub(crate) dv_dyi_all: Vec<T>,
    pub(crate) dv_dyi_tr: Vec<T>,
    /// Real-rate LGM function `H_r(t_k)` at each exposure date `k = 0..nt`.
    pub(crate) h_r_exp: Vec<f64>,
}

pub(crate) fn build_inf_jy_component<T: Real>(
    overlay: &DynamicInfJyOverlay<T>,
    dom_ir: &IrLgm1fParametrization<T>,
    dom_curve: &ZeroCurve<T>,
) -> DynResult<(ZeroCurve<T>, InfJyComponent<T>)> {
    let real_curve = ZeroCurve::try_new(
        dom_curve.reference_date(),
        overlay.real_zero_curve.pillar_times.clone(),
        overlay.real_zero_curve.zero_rates.clone(),
    )
    .map_err(|e| {
        DynamicCapitalKvaError::InvalidConfig(format!("invalid InfJy real_zero_curve: {e}"))
    })?;
    let real_ir = IrLgm1fParametrization::from_hull_white_constant(
        T::from_f64(overlay.real_reversion),
        T::from_f64(overlay.real_vol),
    )?;
    let jy = InfJyComponent::constant_cpi_vol(
        dom_ir.clone(),
        real_ir,
        T::from_f64(overlay.base_cpi),
        T::from_f64(overlay.cpi_vol),
        T::from_f64(overlay.rho_nom_real),
        T::from_f64(overlay.rho_nom_cpi),
        T::from_f64(overlay.rho_real_cpi),
    )?;
    Ok((real_curve, jy))
}

/// Unpivoted lower-triangular $3 \times 3$ Cholesky factor `(l00, l10, l20, l11, l21, l22)` of a
/// PSD step covariance matrix `C` for exact conditioning of `(z_r, y_I) | Δz_0`.
#[inline]
fn unpivoted_cholesky_3x3<T: Real>(cov: [[T; 3]; 3]) -> [T; 6] {
    let (c00, c01, c02) = (cov[0][0], cov[0][1], cov[0][2]);
    let (c11, c12, c22) = (cov[1][1], cov[1][2], cov[2][2]);
    let root = |v: T| if v.val() > 0. { v.sqrt() } else { T::zero() };
    let divide = |x: T, s: T| if s.val() > 0. { x / s } else { T::zero() };
    let l00 = root(c00);
    let l10 = divide(c01, l00);
    let l20 = divide(c02, l00);
    let l11 = root(c11 - l10 * l10);
    let l21 = divide(c12 - l10 * l20, l11);
    let l22 = root(c22 - l20 * l20 - l21 * l21);
    [l00, l10, l20, l11, l21, l22]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn simulate_inf_jy_overlay<T: Real>(
    overlay: &DynamicInfJyOverlay<T>,
    cam: &CrossAssetModel<T>,
    dom_curve: &ZeroCurve<T>,
    sim_times: &[f64],
    exp_to_sim: &[usize],
    exp_times: &[f64],
    cam_states: &[T],
    cam_nums: &[T],
    np: usize,
    seed: u64,
    options: &DynamicCapitalKvaOptions<T>,
) -> DynResult<InfJyPathSim<T>> {
    let need_cfd = options.need_cf_date();
    let (real_curve, jy) = build_inf_jy_component(overlay, &cam.ir[0], dom_curve)?;

    let n_sim = sim_times.len();
    let nt = exp_times.len();
    let dim = cam.state_dim();
    let z0_idx = cam.ir_state_idx(0);
    let n_tr = overlay.trades.len();

    let mut steps = Vec::with_capacity(n_sim.saturating_sub(1));
    for s in 0..n_sim.saturating_sub(1) {
        let stp = jy.step_kernel(dom_curve, &real_curve, sim_times[s], sim_times[s + 1])?;
        steps.push((stp, unpivoted_cholesky_3x3(stp.covariance)));
    }

    // Evolve (z_r, y_I) conditional on the already-simulated domestic nominal z_0 path via the
    // unpivoted lower-triangular 3x3 Cholesky of stp.covariance (preserving exact Q^{N_0} law).
    let rng = PhiloxRng::new(seed ^ 0x4A59_494E_464C_u64);
    let mut zr_sim = vec![T::zero(); n_sim * np];
    let mut yi_sim = vec![T::zero(); n_sim * np];

    for pair in 0..np.div_ceil(2) {
        let p_plus = 2 * pair;
        let p_minus = p_plus + 1;
        let has_minus = p_minus < np;
        for (s, &(stp, [l00, l10, l20, l11, l21, l22])) in steps.iter().enumerate() {
            let draw = rng.normal4(pair as u64, (s as u32).wrapping_add(0x1000));
            for &(p, sgn) in &[(p_plus, 1.0), (p_minus, -1.0)] {
                if p == p_minus && !has_minus {
                    continue;
                }
                let z0_prev = cam_states[(s * np + p) * dim + z0_idx];
                let z0_next = cam_states[((s + 1) * np + p) * dim + z0_idx];
                let xi0 = if l00.val() > 0. {
                    (z0_next - z0_prev) / l00
                } else {
                    T::zero()
                };
                let xi_r = T::from_f64(sgn * draw[0]);
                let xi_i = T::from_f64(sgn * draw[1]);
                let mean = stp.mean_given([z0_prev, zr_sim[s * np + p], yi_sim[s * np + p]]);
                zr_sim[(s + 1) * np + p] = mean[1] + l10 * xi0 + l11 * xi_r;
                yi_sim[(s + 1) * np + p] = mean[2] + l20 * xi0 + l21 * xi_r + l22 * xi_i;
            }
        }
    }

    let mut initial_inflation_delta = OrderedSum::default();
    let mut payments: Vec<Vec<JyPayment<T>>> = (0..nt * np).map(|_| Vec::new()).collect();
    let mut t0_per_trade = Vec::with_capacity(n_tr);
    for tr in &overlay.trades {
        let n = if tr.receive_inflation {
            tr.notional
        } else {
            -tr.notional
        };
        initial_inflation_delta
            .add(n * jy.real_ir().h(tr.maturity) * real_curve.discount_factor(tr.maturity));
        t0_per_trade.push(jy.zciis_npv(
            dom_curve,
            &real_curve,
            0.0,
            tr.maturity,
            tr.fixed_rate,
            tr.notional,
            tr.receive_inflation,
            [T::zero(); 3],
        )?);
    }

    let mut v_all = vec![T::zero(); nt * np];
    let mut cf_all = vec![T::zero(); nt * np];
    let mut cf_date_all = vec![T::zero(); if need_cfd { nt * np } else { 0 }];
    let per_trade = if options.compute_euler_allocation {
        n_tr * nt * np
    } else {
        0
    };
    let mut v_tr = vec![T::zero(); per_trade];
    let mut cf_tr = vec![T::zero(); per_trade];
    let mut cf_date_tr = vec![T::zero(); if need_cfd { per_trade } else { 0 }];
    let mut dv_dz0_all = vec![T::zero(); nt * np];
    let mut dv_dz0_tr = vec![T::zero(); per_trade];
    let mut dv_dzr_neg_all = vec![T::zero(); nt * np];
    let mut dv_dzr_neg_tr = vec![T::zero(); per_trade];
    let mut dv_dyi_all = vec![T::zero(); nt * np];
    let mut dv_dyi_tr = vec![T::zero(); per_trade];
    let h_r_exp: Vec<f64> = exp_times.iter().map(|&t| jy.real_ir().h(t).val()).collect();

    let mut prev_t = 0.0;
    for (m, (&t_m, &sk)) in exp_times.iter().zip(exp_to_sim).enumerate() {
        let dt = t_m - prev_t;
        let gap = options.gap_window(m, exp_times);
        for p in 0..np {
            let idx = m * np + p;
            let z0 = cam_states[(sk * np + p) * dim + z0_idx];
            let zr = zr_sim[sk * np + p];
            let yi = yi_sim[sk * np + p];
            let n0_m = cam_nums[sk * np + p];

            let [
                mut mark,
                mut cash,
                mut dated,
                mut nominal,
                mut real,
                mut inflation,
            ] = [OrderedSum::default(); 6];
            for (ji, tr) in overlay.trades.iter().enumerate() {
                let sgn = if tr.receive_inflation {
                    T::one()
                } else {
                    -T::one()
                };
                let (vt, dz0, dzr_neg, dyi) = if t_m < tr.maturity - time_tol(tr.maturity) {
                    let pn = cam.ir[0].discount_bond(dom_curve, t_m, tr.maturity, z0);
                    let pr = jy
                        .real_ir()
                        .discount_bond(&real_curve, t_m, tr.maturity, zr);
                    let k_g = (T::one() + tr.fixed_rate).powf(tr.maturity);
                    let cpi_leg = yi.exp() * pr;
                    let fix_leg = pn * k_g;
                    let val = tr.notional * sgn * forward_gap(pr, fix_leg, yi, cpi_leg);
                    let dh0 = cam.ir[0].h_increment(t_m, tr.maturity);
                    let dhr = jy.real_ir().h_increment(t_m, tr.maturity);
                    // d(fix_leg)/dz0 = -dh0 * fix_leg => d(-fix_leg)/dz0 = +dh0 * fix_leg
                    let g_z0 = tr.notional * sgn * dh0 * fix_leg;
                    let g_yi = tr.notional * sgn * cpi_leg;
                    let g_zr_neg = dhr * g_yi;
                    (val, g_z0, g_zr_neg, g_yi)
                } else {
                    (T::zero(), T::zero(), T::zero(), T::zero())
                };
                let current = dt > 0. && CashflowWindow::new(prev_t, t_m).contains(tr.maturity);
                let unpaid = gap.is_some_and(|window| window.contains(tr.maturity));
                let (mut cft, mut cfd) = (T::zero(), T::zero());
                if (current || unpaid)
                    && let Some(pk) = nearest_time_index(sim_times, tr.maturity)
                {
                    let y = yi_sim[pk * np + p];
                    let index = y.exp();
                    let fixed = (T::one() + tr.fixed_rate).powf(tr.maturity);
                    let growth = if tr.maturity < t_m - time_tol(t_m) {
                        n0_m / cam_nums[pk * np + p]
                    } else {
                        T::one()
                    };
                    let cash = tr.notional * sgn * forward_gap(T::one(), fixed, y, index) * growth;
                    if current {
                        cft = cash;
                    }
                    if unpaid {
                        if need_cfd {
                            cfd = cash;
                        }
                        payments[idx].push(JyPayment {
                            trade: ji,
                            time: tr.maturity,
                            real_h: jy.real_ir().h(tr.maturity).val(),
                            cash,
                            inflation_leg: tr.notional * sgn * index * growth,
                        });
                    }
                }
                if options.compute_euler_allocation {
                    let ti_idx = (ji * nt + m) * np + p;
                    v_tr[ti_idx] = vt;
                    cf_tr[ti_idx] = cft;
                    dv_dz0_tr[ti_idx] = dz0;
                    dv_dzr_neg_tr[ti_idx] = dzr_neg;
                    dv_dyi_tr[ti_idx] = dyi;
                    if need_cfd {
                        cf_date_tr[ti_idx] = cfd;
                    }
                }
                mark.add(vt);
                cash.add(cft);
                nominal.add(dz0);
                real.add(dzr_neg);
                inflation.add(dyi);
                if need_cfd {
                    dated.add(cfd);
                }
            }
            v_all[idx] = mark.value();
            cf_all[idx] = cash.value();
            dv_dz0_all[idx] = nominal.value();
            dv_dzr_neg_all[idx] = real.value();
            dv_dyi_all[idx] = inflation.value();
            if need_cfd {
                cf_date_all[idx] = dated.value();
            }
        }
        prev_t = t_m;
    }

    Ok(InfJyPathSim {
        payments,
        initial_inflation_delta: initial_inflation_delta.value(),
        t0_per_trade,
        v_all,
        cf_all,
        cf_date_all,
        v_tr,
        cf_tr,
        cf_date_tr,
        dv_dz0_all,
        dv_dz0_tr,
        dv_dzr_neg_all,
        dv_dzr_neg_tr,
        dv_dyi_all,
        dv_dyi_tr,
        h_r_exp,
    })
}

// ===========================================================================
// 2. Option Forward Rate/FX & Unified Analytical Trade State Gradients
// ===========================================================================

/// Past-reset state derivative entry `(trade_idx, reset_time, state_idx, dV/dX_reset)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TradeResetDeriv<T: Real> {
    pub(crate) trade_idx: usize,
    pub(crate) reset_time: f64,
    pub(crate) state_idx: usize,
    pub(crate) deriv: T,
    /// Unsettled cash enters closeout after margining, never the collateral call.
    pub(super) cashflow: bool,
    /// `Some((berm_idx, ex_idx))` for post-exercise physical Bermudan swap resets;
    /// `None` for deterministic non-Bermudan resets.
    pub(crate) berm_ex: Option<(usize, usize)>,
}

/// Returns the active past floating reset time of a vanilla swap at `t_m`, if any.
pub(crate) fn vanilla_swap_active_reset_time(
    s: &crate::cam_amc_cube::CamVanillaSwap<f64>,
    t_m: f64,
) -> Option<f64> {
    let &t_last = s.payment_times.last()?;
    if t_m >= t_last - time_tol(t_last) {
        return None;
    }
    let first_idx = s
        .payment_times
        .iter()
        .position(|&tp| tp > t_m + time_tol(tp))?;
    let s_first = if first_idx == 0 {
        s.start_time
    } else {
        s.payment_times[first_idx - 1]
    };
    (s_first < t_m - time_tol(t_m)).then_some(s_first)
}

/// Use the actual underlying start for the par quote, independently of
/// CRE52's exercise dates. A small positive annuity is still meaningful.
pub(super) fn swaption_forward<P: GradPricingOps>(
    ctx: &P,
    option: &crate::cg_xva_sensi::CamBermudanSwaption,
    now: f64,
    state: &[P::S],
) -> P::S {
    let strike = ctx.scalar(option.fixed_rate);
    let Some(j) = option
        .exercise_times
        .iter()
        .position(|&t| t > now + time_tol(t))
    else {
        return strike;
    };
    let start = option
        .swap_start_times
        .as_ref()
        .map_or(option.exercise_times[j], |s| s[j]);
    let end = *option.payment_times.last().expect("validated schedule");
    let c = option.ccy_idx;
    let z = state[ctx.ir_state_idx(c)];
    let bond = |t| ctx.discount_bond(c, now, t, z);
    let numerator = bond(start) - bond(end);
    let mut ann = ctx.zero();
    for (&tp, &tau) in option.payment_times.iter().zip(&option.accruals) {
        if tp > start + time_tol(tp) {
            ann += ctx.scale(bond(tp), tau);
        }
    }
    let safe = ctx.select(-ann, ctx.one(), ann);
    ctx.select(-ann, strike, numerator / safe)
}

pub(super) fn eval_option_fwds<P: GradPricingOps, T: Real>(
    ctx: &P,
    trades: &[CgXvaTradeSpec],
    layout: &DynSaccrLayout<T>,
    now: f64,
    state: &[P::S],
    exercised: impl Fn(usize) -> bool,
    out: &mut [P::S],
) {
    for tm in &layout.trades {
        match tm.option {
            DynSaccrOptionMeta::FxOption {
                opt_idx, expiry, ..
            } => {
                if now < expiry - time_tol(expiry)
                    && let CgXvaTradeSpec::FxOption(o) = &trades[tm.trade_idx]
                {
                    let c = o.foreign_ccy_idx;
                    let bond = |i| ctx.discount_bond(i, now, expiry, state[ctx.ir_state_idx(i)]);
                    out[opt_idx] = ctx.fx_spot(state, c) * bond(c) / bond(0);
                } else {
                    out[opt_idx] = ctx.zero();
                }
            }
            DynSaccrOptionMeta::BermudanSwaption {
                opt_idx, berm_idx, ..
            } => {
                if let CgXvaTradeSpec::BermudanSwaption(b) = &trades[tm.trade_idx] {
                    out[opt_idx] = if exercised(berm_idx) {
                        ctx.scalar(b.fixed_rate)
                    } else {
                        swaption_forward(ctx, b, now, state)
                    };
                }
            }
            DynSaccrOptionMeta::None => {}
        }
    }
}

// In discounted coordinates the strike delta is the spot delta of the
// opposite option with the two legs exchanged.
fn fx_option_deltas<T: Real>(f: T, k: T, std: T, call: bool) -> [T; 2] {
    [
        ql_vol::black_scholes_delta(f, k, std, T::one(), T::zero(), T::zero(), call),
        ql_vol::black_scholes_delta(k, f, std, T::one(), T::zero(), T::zero(), !call),
    ]
}

use crate::cam_amc_cube::FloatingCurve;
pub(super) trait GradPricingOps {
    type S: Copy
        + std::ops::Add<Output = Self::S>
        + std::ops::Sub<Output = Self::S>
        + std::ops::Mul<Output = Self::S>
        + std::ops::Div<Output = Self::S>
        + std::ops::AddAssign
        + std::ops::SubAssign
        + std::ops::Neg<Output = Self::S>;
    fn rates(&self, c: usize) -> impl FloatingCurve<Self::S>;
    fn zero(&self) -> Self::S;
    fn one(&self) -> Self::S;
    fn scalar(&self, v: f64) -> Self::S;
    fn scale(&self, x: Self::S, c: f64) -> Self::S;
    fn add_f64(&self, x: Self::S, c: f64) -> Self::S;
    fn exp(&self, x: Self::S) -> Self::S;
    fn select(&self, x: Self::S, pos: Self::S, neg: Self::S) -> Self::S;
    fn cds_projection(
        &self,
        h: CdsHazard<Self::S>,
        a: Self::S,
        b: Self::S,
    ) -> (Self::S, Self::S, Self::S);
    fn fx_deltas(&self, f: Self::S, k: Self::S, std: Self::S, call: bool) -> [Self::S; 2];
    fn ir_state_idx(&self, ccy_idx: usize) -> usize;
    fn fx_state_idx(&self, fx_idx: usize) -> usize;
    fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize);
    fn inf_currency_idx(&self, inf_idx: usize) -> usize;
    fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize);
    fn ir_h(&self, ccy_idx: usize, t: f64) -> Self::S;
    fn ir_dh(&self, ccy: usize, start: f64, end: f64) -> Self::S;
    fn inf_h(&self, inf_idx: usize, t: f64) -> Self::S;
    fn cr_h(&self, cr_idx: usize, t: f64) -> Self::S;
    fn discount_bond(&self, ccy_idx: usize, t: f64, mat: f64, z: Self::S) -> Self::S;
    fn fx_spot(&self, state: &[Self::S], ccy_idx: usize) -> Self::S;
}

pub(super) struct ScalarGradCtx<'a, T: Real> {
    pub(super) cam: &'a CrossAssetModel<T>,
    pub(super) curves: &'a [ZeroCurve<T>],
}

impl<T: Real> GradPricingOps for ScalarGradCtx<'_, T> {
    type S = T;
    fn rates(&self, c: usize) -> impl FloatingCurve<T> {
        (&self.cam.ir[c], &self.curves[c])
    }
    #[inline]
    fn zero(&self) -> T {
        T::zero()
    }
    #[inline]
    fn one(&self) -> T {
        T::one()
    }
    #[inline]
    fn scalar(&self, v: f64) -> T {
        T::from_f64(v)
    }
    #[inline]
    fn scale(&self, x: T, c: f64) -> T {
        x * T::from_f64(c)
    }
    #[inline]
    fn add_f64(&self, x: T, c: f64) -> T {
        x + T::from_f64(c)
    }
    #[inline]
    fn cds_projection(&self, h: CdsHazard<T>, a: T, b: T) -> (T, T, T) {
        h.project(a, b, T::exp, T::exp_m1, T::select_ge_zero)
    }
    #[inline]
    fn select(&self, x: T, pos: T, neg: T) -> T {
        x.select_ge_zero(pos, neg)
    }
    #[inline]
    fn exp(&self, x: T) -> T {
        Real::exp(x)
    }
    #[inline]
    fn fx_deltas(&self, f: T, k: T, std: T, call: bool) -> [T; 2] {
        fx_option_deltas(f, k, std, call)
    }
    #[inline]
    fn ir_state_idx(&self, ccy_idx: usize) -> usize {
        self.cam.ir_state_idx(ccy_idx)
    }
    #[inline]
    fn fx_state_idx(&self, fx_idx: usize) -> usize {
        self.cam.fx_state_idx(fx_idx)
    }
    #[inline]
    fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize) {
        self.cam.inf_state_indices(inf_idx)
    }
    #[inline]
    fn inf_currency_idx(&self, inf_idx: usize) -> usize {
        self.cam.inf[inf_idx].currency_idx()
    }
    #[inline]
    fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize) {
        self.cam.cr_state_indices(cr_idx)
    }
    #[inline]
    fn ir_h(&self, ccy_idx: usize, t: f64) -> T {
        self.cam.ir[ccy_idx].h(t)
    }
    #[inline]
    fn ir_dh(&self, ccy: usize, start: f64, end: f64) -> T {
        self.cam.ir[ccy].h_increment(start, end)
    }
    #[inline]
    fn inf_h(&self, inf_idx: usize, t: f64) -> T {
        self.cam.inf[inf_idx].h(t)
    }
    #[inline]
    fn cr_h(&self, cr_idx: usize, t: f64) -> T {
        self.cam.cr[cr_idx].h(t)
    }
    #[inline]
    fn discount_bond(&self, ccy_idx: usize, t: f64, mat: f64, z: T) -> T {
        self.cam.ir[ccy_idx].discount_bond(&self.curves[ccy_idx], t, mat, z)
    }
    #[inline]
    fn fx_spot(&self, state: &[T], ccy_idx: usize) -> T {
        if ccy_idx == 0 {
            T::one()
        } else {
            state[self.cam.fx_state_idx(ccy_idx - 1)].exp()
        }
    }
}

impl GradPricingOps for SimdPricingCtx<'_> {
    type S = TapeVar8;
    fn rates(&self, c: usize) -> impl FloatingCurve<TapeVar8> {
        (self, c)
    }
    #[inline]
    fn zero(&self) -> TapeVar8 {
        TapeVar8::zero()
    }
    #[inline]
    fn one(&self) -> TapeVar8 {
        TapeVar8::one()
    }
    #[inline]
    fn scalar(&self, v: f64) -> TapeVar8 {
        TapeVar8::from_f64(v)
    }
    #[inline]
    fn scale(&self, x: TapeVar8, c: f64) -> TapeVar8 {
        x * c
    }
    #[inline]
    fn add_f64(&self, x: TapeVar8, c: f64) -> TapeVar8 {
        x + c
    }
    #[inline]
    fn cds_projection(
        &self,
        h: CdsHazard<TapeVar8>,
        a: TapeVar8,
        b: TapeVar8,
    ) -> (TapeVar8, TapeVar8, TapeVar8) {
        h.project(
            a,
            b,
            TapeVar8::exp,
            TapeVar8::exp_m1,
            TapeVar8::select_ge_zero,
        )
    }
    #[inline]
    fn select(&self, x: TapeVar8, pos: TapeVar8, neg: TapeVar8) -> TapeVar8 {
        x.select_ge_zero(pos, neg)
    }
    #[inline]
    fn exp(&self, x: TapeVar8) -> TapeVar8 {
        TapeVar8::exp(x)
    }
    #[inline]
    fn fx_deltas(&self, f: TapeVar8, k: TapeVar8, std: TapeVar8, call: bool) -> [TapeVar8; 2] {
        if needs_scalar_black(f, k, std) {
            lift_fx_option(f, k, std, |f, k, s| fx_option_deltas(f, k, s, call))
        } else {
            let phi = if call { 1. } else { -1. };
            let d1 = ((f / k).ln() + std * std * 0.5) / std;
            let d2 = d1 - std;
            [(d1 * phi).norm_cdf() * phi, (d2 * phi).norm_cdf() * (-phi)]
        }
    }
    #[inline]
    fn ir_state_idx(&self, ccy_idx: usize) -> usize {
        self.cam.ir_state_idx(ccy_idx)
    }
    #[inline]
    fn fx_state_idx(&self, fx_idx: usize) -> usize {
        self.cam.fx_state_idx(fx_idx)
    }
    #[inline]
    fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize) {
        self.cam.inf_state_indices(inf_idx)
    }
    #[inline]
    fn inf_currency_idx(&self, inf_idx: usize) -> usize {
        self.cam.inf[inf_idx].currency_idx()
    }
    #[inline]
    fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize) {
        self.cam.cr_state_indices(cr_idx)
    }
    #[inline]
    fn ir_h(&self, ccy_idx: usize, t: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.ir[ccy_idx].h(t))
    }
    #[inline]
    fn ir_dh(&self, ccy: usize, start: f64, end: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.ir[ccy].h_increment(start, end))
    }
    #[inline]
    fn inf_h(&self, inf_idx: usize, t: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.inf[inf_idx].h(t))
    }
    #[inline]
    fn cr_h(&self, cr_idx: usize, t: f64) -> TapeVar8 {
        TapeVar8::from_f64(self.cam.cr[cr_idx].h(t))
    }
    #[inline]
    fn discount_bond(&self, ccy_idx: usize, t: f64, mat: f64, z: TapeVar8) -> TapeVar8 {
        SimdPricingCtx::discount_bond(self, ccy_idx, t, mat, z)
    }
    #[inline]
    fn fx_spot(&self, state: &[TapeVar8], ccy_idx: usize) -> TapeVar8 {
        SimdPricingCtx::fx_spot(self, state, ccy_idx)
    }
}

trait ResetSink<S> {
    fn push_reset(&mut self, reset_time: f64, state_idx: usize, deriv: S);
}

struct ScalarResetSink<'a, T: Real> {
    out: &'a mut Vec<TradeResetDeriv<T>>,
    trade_idx: usize,
    berm_ex: Option<(usize, usize)>,
}

impl<T: Real> ResetSink<T> for ScalarResetSink<'_, T> {
    #[inline]
    fn push_reset(&mut self, reset_time: f64, state_idx: usize, deriv: T) {
        self.out.push(TradeResetDeriv {
            trade_idx: self.trade_idx,
            reset_time,
            state_idx,
            deriv,
            cashflow: false,
            berm_ex: self.berm_ex,
        });
    }
}

impl ResetSink<TapeVar8> for Vec<TapeVar8> {
    #[inline]
    fn push_reset(&mut self, _reset_time: f64, _state_idx: usize, deriv: TapeVar8) {
        self.push(deriv);
    }
}

type LegGradWithReset<S> = (S, S, Option<(f64, S)>);

#[allow(clippy::too_many_arguments)]
fn floating_leg_pv_and_grad_generic<P: GradPricingOps>(
    ctx: &P,
    ccy_idx: usize,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    spread: f64,
    t_m: f64,
    z_now: P::S,
    z_at_reset: impl FnMut(f64) -> Option<P::S>,
) -> LegGradWithReset<P::S> {
    let Some(first_idx) = payment_times.iter().position(|&tp| tp > t_m + time_tol(tp)) else {
        return (ctx.zero(), ctx.zero(), None);
    };
    let s_first = if first_idx == 0 {
        start_time
    } else {
        payment_times[first_idx - 1]
    };
    let t_first = payment_times[first_idx];
    let Some(&t_last) = payment_times.last() else {
        return (ctx.zero(), ctx.zero(), None);
    };

    let leg = ctx
        .rates(ccy_idx)
        .leg(t_m, z_now, s_first, t_first, t_last, z_at_reset);
    let mut pv = leg.value;
    let reset_opt = leg
        .reset
        .map(|s| (s, ctx.ir_dh(ccy_idx, s, t_first) * leg.head));
    // Differentiate the net present value without subtracting nearly equal duration terms.
    let mut dpv =
        ctx.ir_dh(ccy_idx, leg.front, t_last) * leg.tail - ctx.ir_dh(ccy_idx, t_m, leg.front) * pv;
    if spread != 0.0 {
        for j in first_idx..payment_times.len() {
            let tp = payment_times[j];
            let pj = ctx.discount_bond(ccy_idx, t_m, tp, z_now);
            let coeff = spread * accruals[j];
            pv += ctx.scale(pj, coeff);
            dpv -= ctx.scale(ctx.ir_dh(ccy_idx, t_m, tp) * pj, coeff);
        }
    }
    (pv, dpv, reset_opt)
}

#[allow(clippy::too_many_arguments)]
fn fixed_leg_pv_and_grad_generic<P: GradPricingOps>(
    ctx: &P,
    ccy_idx: usize,
    payment_times: &[f64],
    accruals: &[f64],
    fixed_rate: f64,
    t_m: f64,
    z_now: P::S,
) -> (P::S, P::S) {
    let (mut pv, mut dpv) = (ctx.zero(), ctx.zero());
    for (&tp, &tau) in payment_times.iter().zip(accruals) {
        if tp > t_m + time_tol(tp) {
            let pj = ctx.discount_bond(ccy_idx, t_m, tp, z_now);
            let w = fixed_rate * tau;
            pv += ctx.scale(pj, w);
            dpv -= ctx.scale(ctx.ir_dh(ccy_idx, t_m, tp) * pj, w);
        }
    }
    (pv, dpv)
}

#[allow(clippy::too_many_arguments)]
fn xccy_leg_pv_and_grad_generic<P: GradPricingOps>(
    ctx: &P,
    ccy_idx: usize,
    notional: f64,
    start_time: f64,
    payment_times: &[f64],
    accruals: &[f64],
    leg: XccyLegKind<f64>,
    ex_init: bool,
    ex_final: bool,
    t_m: f64,
    z_now: P::S,
    z_at_reset: impl FnMut(f64) -> Option<P::S>,
) -> LegGradWithReset<P::S> {
    let Some(&t_last) = payment_times.last() else {
        return (ctx.zero(), ctx.zero(), None);
    };
    if t_m >= t_last - time_tol(t_last) {
        return (ctx.zero(), ctx.zero(), None);
    }
    let (mut pv, mut dpv, mut rst) = match leg {
        XccyLegKind::Fixed { rate } => {
            let (p, dp) = fixed_leg_pv_and_grad_generic(
                ctx,
                ccy_idx,
                payment_times,
                accruals,
                rate,
                t_m,
                z_now,
            );
            (p, dp, None)
        }
        XccyLegKind::Floating { spread } => floating_leg_pv_and_grad_generic(
            ctx,
            ccy_idx,
            start_time,
            payment_times,
            accruals,
            spread,
            t_m,
            z_now,
            z_at_reset,
        ),
    };
    if ex_final {
        let pl = ctx.discount_bond(ccy_idx, t_m, t_last, z_now);
        pv += pl;
        dpv -= ctx.ir_dh(ccy_idx, t_m, t_last) * pl;
    }
    if ex_init && t_m < start_time - time_tol(start_time) {
        let ps = ctx.discount_bond(ccy_idx, t_m, start_time, z_now);
        pv -= ps;
        dpv += ctx.ir_dh(ccy_idx, t_m, start_time) * ps;
    }
    if let Some((_, ref mut dr)) = rst {
        *dr = ctx.scale(*dr, notional);
    }
    (ctx.scale(pv, notional), ctx.scale(dpv, notional), rst)
}

struct VanillaSwapGradParts<S> {
    value: S,
    zi: usize,
    dz: S,
    dfx: Option<(usize, S)>,
    dr: Option<(f64, S)>,
}

fn eval_vanilla_swap_parts<P: GradPricingOps>(
    ctx: &P,
    s: &crate::cam_amc_cube::CamVanillaSwap<f64>,
    t_m: f64,
    state: &[P::S],
    mut state_at_time: impl FnMut(usize, f64) -> Option<P::S>,
) -> Option<VanillaSwapGradParts<P::S>> {
    let &t_last = s.payment_times.last()?;
    if t_m >= t_last - time_tol(t_last) {
        return None;
    }
    let zi = ctx.ir_state_idx(s.ccy_idx);
    let z_c = state[zi];
    let (fl_pv, fl_dz, fl_rst) = floating_leg_pv_and_grad_generic(
        ctx,
        s.ccy_idx,
        s.start_time,
        &s.payment_times,
        &s.accruals,
        0.0,
        t_m,
        z_c,
        |ts| state_at_time(zi, ts),
    );
    let (fx_pv, fx_dz) = fixed_leg_pv_and_grad_generic(
        ctx,
        s.ccy_idx,
        &s.payment_times,
        &s.accruals,
        s.fixed_rate,
        t_m,
        z_c,
    );
    let sgn = if s.is_payer { s.notional } else { -s.notional };
    let s_fx = ctx.fx_spot(state, s.ccy_idx);
    let dz = ctx.scale((fl_dz - fx_dz) * s_fx, sgn);
    let value = ctx.scale((fl_pv - fx_pv) * s_fx, sgn);
    let dfx = (s.ccy_idx > 0).then(|| (ctx.fx_state_idx(s.ccy_idx - 1), value));
    let dr = fl_rst.map(|(rt, r)| (rt, ctx.scale(r * s_fx, sgn)));
    Some(VanillaSwapGradParts {
        value,
        zi,
        dz,
        dfx,
        dr,
    })
}

/// Unified analytical state gradient $\nabla_{X_k} V_i(t_k, X_k)$ shared by `<T: Real>` and
/// 8-lane SIMD `TapeVar8`, guaranteeing identical reset-slot layout across scalar and SIMD paths.
#[allow(clippy::too_many_arguments)]
fn eval_trade_state_grad_generic<P: GradPricingOps>(
    ctx: &P,
    trade: &CgXvaTradeSpec,
    precomp: &TradePrecompEntry<P::S>,
    eval_idx: usize,
    t_m: f64,
    state: &[P::S],
    mut state_at_time: impl FnMut(usize, f64) -> Option<P::S>,
    grad_out: &mut [P::S],
    resets: &mut impl ResetSink<P::S>,
) {
    match (trade, precomp) {
        (CgXvaTradeSpec::VanillaSwap(s), _) => {
            if let Some(g) = eval_vanilla_swap_parts(ctx, s, t_m, state, state_at_time) {
                grad_out[g.zi] += g.dz;
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += g_fx;
                }
                if let Some((rt, r)) = g.dr {
                    resets.push_reset(rt, g.zi, r);
                }
            }
        }
        (CgXvaTradeSpec::FxForward(f), _) => {
            if t_m >= f.maturity - time_tol(f.maturity) {
                return;
            }
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(f.foreign_ccy_idx);
            let fx_i = ctx.fx_state_idx(f.foreign_ccy_idx - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let p0 = ctx.discount_bond(0, t_m, f.maturity, state[z0_i]);
            let pf = ctx.discount_bond(f.foreign_ccy_idx, t_m, f.maturity, state[zf_i]);
            let sgn = if f.receive_foreign { 1.0 } else { -1.0 };
            let f_leg = ctx.scale(s_fx * pf, sgn * f.foreign_notional);
            let d_leg = ctx.scale(p0, sgn * f.domestic_notional);
            grad_out[fx_i] += f_leg;
            grad_out[zf_i] -= ctx.ir_dh(f.foreign_ccy_idx, t_m, f.maturity) * f_leg;
            grad_out[z0_i] += ctx.ir_dh(0, t_m, f.maturity) * d_leg;
        }
        (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(x.foreign_ccy_idx);
            let fx_i = ctx.fx_state_idx(x.foreign_ccy_idx - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let (_, dom_dz, dom_rst) = xccy_leg_pv_and_grad_generic(
                ctx,
                0,
                x.domestic_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.domestic_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[z0_i],
                |ts| state_at_time(z0_i, ts),
            );
            let (for_pv, for_dz, for_rst) = xccy_leg_pv_and_grad_generic(
                ctx,
                x.foreign_ccy_idx,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[zf_i],
                |ts| state_at_time(zf_i, ts),
            );
            let sgn = if x.receive_foreign_leg { 1.0 } else { -1.0 };
            grad_out[fx_i] += ctx.scale(s_fx * for_pv, sgn);
            grad_out[zf_i] += ctx.scale(s_fx * for_dz, sgn);
            grad_out[z0_i] -= ctx.scale(dom_dz, sgn);
            if let Some((rt, dr)) = dom_rst {
                resets.push_reset(rt, z0_i, ctx.scale(dr, -sgn));
            }
            if let Some((rt, dr)) = for_rst {
                resets.push_reset(rt, zf_i, ctx.scale(s_fx * dr, sgn));
            }
        }
        (CgXvaTradeSpec::FxOption(opt), TradePrecompEntry::FxOption { std_per_eval }) => {
            if t_m >= opt.expiry - time_tol(opt.expiry) {
                return;
            }
            let Some(std) = std_per_eval[eval_idx] else {
                return;
            };
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(opt.foreign_ccy_idx);
            let fx_i = ctx.fx_state_idx(opt.foreign_ccy_idx - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let p0 = ctx.discount_bond(0, t_m, opt.expiry, state[z0_i]);
            let pf = ctx.discount_bond(opt.foreign_ccy_idx, t_m, opt.expiry, state[zf_i]);
            let f = s_fx * pf;
            let k = ctx.scale(p0, opt.strike);
            let sgn = if opt.is_long {
                opt.foreign_notional
            } else {
                -opt.foreign_notional
            };
            let [df, dk] = ctx.fx_deltas(f, k, std, opt.is_call);
            let d_fx = ctx.scale(f * df, sgn);
            grad_out[fx_i] += d_fx;
            grad_out[zf_i] -= ctx.ir_dh(opt.foreign_ccy_idx, t_m, opt.expiry) * d_fx;
            grad_out[z0_i] -= ctx.ir_dh(0, t_m, opt.expiry) * ctx.scale(k * dk, sgn);
        }
        (CgXvaTradeSpec::MtmResetXccy(x), TradePrecompEntry::MtmResetXccy { conv_per_eval }) => {
            let Some(&t_last) = x.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let f_ccy = x.foreign_ccy_idx;
            let z0_i = ctx.ir_state_idx(0);
            let zf_i = ctx.ir_state_idx(f_ccy);
            let fx_i = ctx.fx_state_idx(f_ccy - 1);
            let s_fx = ctx.exp(state[fx_i]);
            let sgn = if x.receive_foreign_leg { 1.0 } else { -1.0 };
            let (for_pv, for_dz, for_rst) = xccy_leg_pv_and_grad_generic(
                ctx,
                f_ccy,
                x.foreign_notional,
                x.start_time,
                &x.payment_times,
                &x.accruals,
                x.foreign_leg,
                x.exchange_initial_notional,
                x.exchange_final_notional,
                t_m,
                state[zf_i],
                |ts| state_at_time(zf_i, ts),
            );
            grad_out[fx_i] += ctx.scale(s_fx * for_pv, sgn);
            grad_out[zf_i] += ctx.scale(s_fx * for_dz, sgn);
            if let Some((rt, dr)) = for_rst {
                resets.push_reset(rt, zf_i, ctx.scale(s_fx * dr, sgn));
            }
            // Domestic FX-resetting leg gradient.
            let nf = x.foreign_notional;
            let conv = &conv_per_eval[eval_idx];
            if x.exchange_initial_notional && t_m < x.start_time - time_tol(x.start_time) {
                let pf_s = ctx.discount_bond(f_ccy, t_m, x.start_time, state[zf_i]);
                let term = ctx.scale(s_fx * pf_s, nf * sgn);
                grad_out[fx_i] += term;
                grad_out[zf_i] -= ctx.ir_dh(f_ccy, t_m, x.start_time) * term;
            }
            let Some(first_idx) = x
                .payment_times
                .iter()
                .position(|&tp| tp > t_m + time_tol(tp))
            else {
                return;
            };
            let n_per = x.payment_times.len();
            for j in first_idx..n_per {
                let s_j = if j == 0 {
                    x.start_time
                } else {
                    x.payment_times[j - 1]
                };
                let t_j = x.payment_times[j];
                let tau_j = x.accruals[j];
                let returns_principal = x.returns_principal(j);
                if s_j <= t_m + time_tol(t_m) {
                    let z0_s = state_at_time(z0_i, s_j).unwrap_or(state[z0_i]);
                    let fx_s = state_at_time(fx_i, s_j).map_or(s_fx, |xv| ctx.exp(xv));
                    let p0_tj = ctx.discount_bond(0, t_m, t_j, state[z0_i]);
                    let (mult, dr_z0s) = match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let pr = if returns_principal { 1.0 } else { 0.0 };
                            (ctx.scalar(rate * tau_j + pr), None)
                        }
                        XccyLegKind::Floating { spread } => {
                            let p0_st = ctx.discount_bond(0, s_j, t_j, z0_s);
                            let inv_p = ctx.one() / p0_st;
                            let ex = if returns_principal { 0.0 } else { -1.0 };
                            // Always emit a reset slot for a floating domestic reset (0 when h(t_j) == h(s_j)).
                            (
                                ctx.add_f64(inv_p, spread * tau_j + ex),
                                Some(ctx.ir_dh(0, s_j, t_j) * inv_p),
                            )
                        }
                    };
                    let term = ctx.scale(fx_s * mult * p0_tj, nf);
                    grad_out[z0_i] += ctx.scale(ctx.ir_dh(0, t_m, t_j) * term, sgn);
                    resets.push_reset(s_j, fx_i, ctx.scale(term, -sgn));
                    if let Some(dr) = dr_z0s {
                        resets.push_reset(s_j, z0_i, ctx.scale(fx_s * dr * p0_tj, -sgn * nf));
                    }
                } else {
                    let pf_sj = ctx.discount_bond(f_ccy, t_m, s_j, state[zf_i]);
                    let p0_sj = ctx.discount_bond(0, t_m, s_j, state[z0_i]);
                    let p0_tj = ctx.discount_bond(0, t_m, t_j, state[z0_i]);
                    let a_j = s_fx * pf_sj * (p0_tj / p0_sj) * conv[j];
                    let add_a = |c_a: f64, g: &mut [P::S]| {
                        let t_a = ctx.scale(a_j, nf * c_a * sgn);
                        g[fx_i] -= t_a;
                        g[zf_i] += ctx.ir_dh(f_ccy, t_m, s_j) * t_a;
                        g[z0_i] += ctx.ir_dh(0, s_j, t_j) * t_a;
                    };
                    match x.domestic_leg {
                        XccyLegKind::Fixed { rate } => {
                            let mult = if returns_principal {
                                1.0 + rate * tau_j
                            } else {
                                rate * tau_j
                            };
                            add_a(mult, grad_out);
                        }
                        XccyLegKind::Floating { spread } => {
                            let f_t = ctx.scale(s_fx * pf_sj, nf * sgn);
                            grad_out[fx_i] -= f_t;
                            grad_out[zf_i] += ctx.ir_dh(f_ccy, t_m, s_j) * f_t;
                            let am = if returns_principal {
                                spread * tau_j
                            } else {
                                spread * tau_j - 1.0
                            };
                            if am != 0.0 {
                                add_a(am, grad_out);
                            }
                        }
                    }
                }
                if j + 1 < n_per {
                    let pf_tj = ctx.discount_bond(f_ccy, t_m, t_j, state[zf_i]);
                    let term = ctx.scale(s_fx * pf_tj, nf * sgn);
                    grad_out[fx_i] += term;
                    grad_out[zf_i] -= ctx.ir_dh(f_ccy, t_m, t_j) * term;
                }
            }
        }
        (
            CgXvaTradeSpec::Zciis(z),
            TradePrecompEntry::Zciis {
                g0,
                delta_v_per_eval,
                ..
            },
        ) => {
            if t_m >= z.maturity - time_tol(z.maturity) {
                return;
            }
            let ccy = ctx.inf_currency_idx(z.inf_idx);
            let (zi, yi) = ctx.inf_state_indices(z.inf_idx);
            let zc_i = ctx.ir_state_idx(ccy);
            let nom = ctx.discount_bond(ccy, t_m, z.maturity, state[zc_i]);
            let h_it = ctx.inf_h(z.inf_idx, z.maturity);
            let cpi_b =
                *g0 * ctx.exp(h_it * state[zi] - state[yi] + delta_v_per_eval[eval_idx]) * nom;
            let ff = ((1.0 + z.fixed_rate).ln() * z.fixed_term_years).exp();
            let fix_b = ctx.scale(nom, ff);
            let sgn = if z.receive_inflation {
                z.notional
            } else {
                -z.notional
            };
            let s_fx = ctx.fx_spot(state, ccy);
            let v_ccy = ctx.scale(cpi_b - fix_b, sgn);
            grad_out[zc_i] -= ctx.ir_dh(ccy, t_m, z.maturity) * v_ccy * s_fx;
            grad_out[zi] += ctx.scale(h_it * cpi_b * s_fx, sgn);
            grad_out[yi] -= ctx.scale(cpi_b * s_fx, sgn);
            if ccy > 0 {
                grad_out[ctx.fx_state_idx(ccy - 1)] += v_ccy * s_fx;
            }
        }
        (
            CgXvaTradeSpec::Cds(c),
            TradePrecompEntry::Cds {
                hazards,
                dv_s_per_eval,
                dv_s_at_start,
                dv_t_mid_per_eval,
                dv_t_pay_per_eval,
                ..
            },
        ) => {
            let Some(&t_last) = c.payment_times.last() else {
                return;
            };
            if t_m >= t_last - time_tol(t_last) {
                return;
            }
            let ccy = c.ccy_idx;
            let (zcr_i, ycr_i) = ctx.cr_state_indices(c.cr_idx);
            let zc_i = ctx.ir_state_idx(ccy);
            let z_cr = state[zcr_i];
            let y_cr = state[ycr_i];
            let z_c = state[zc_i];
            let lgd = 1.0 - c.recovery_rate;
            let sgn = if c.buy_protection {
                c.notional
            } else {
                -c.notional
            };
            let s_fx = ctx.fx_spot(state, ccy);
            let (mut v_ccy, mut dz_c, mut dz_cr, mut dy_cr) =
                (ctx.zero(), ctx.zero(), ctx.zero(), ctx.zero());
            for (j, (&t_j, &tau_j)) in c.payment_times.iter().zip(&c.accruals).enumerate() {
                if t_m >= t_j - time_tol(t_j) {
                    continue;
                }
                let s_j = if j == 0 {
                    c.start_time
                } else {
                    c.payment_times[j - 1]
                };
                let m_j = 0.5 * (s_j + t_j);
                let h_tj = ctx.cr_h(c.cr_idx, t_j);
                let q_pay =
                    ctx.exp(-h_tj * z_cr + y_cr + dv_t_pay_per_eval[eval_idx][j] - hazards[j].pay);
                let p_pay = ctx.discount_bond(ccy, t_m, t_j, z_c);
                let coup = ctx.scale(q_pay * p_pay, c.spread * tau_j);
                v_ccy -= coup;
                dz_c += ctx.ir_dh(ccy, t_m, t_j) * coup;
                dz_cr += h_tj * coup;
                dy_cr -= coup;

                if t_m < m_j - time_tol(m_j) {
                    let h_sj = ctx.cr_h(c.cr_idx, s_j);
                    let p_mid = ctx.discount_bond(ccy, t_m, m_j, z_c);
                    let net_c = lgd - 0.5 * c.spread * tau_j;
                    let locked = s_j <= t_m + time_tol(t_m);
                    let a = if locked {
                        let zs = state_at_time(zcr_i, s_j).unwrap_or(z_cr);
                        let ys = state_at_time(ycr_i, s_j).unwrap_or(y_cr);
                        -h_sj * zs + ys + dv_s_at_start[j]
                    } else {
                        -h_sj * z_cr + y_cr + dv_s_per_eval[eval_idx][j]
                    };
                    let b = -h_tj * z_cr + y_cr + dv_t_mid_per_eval[eval_idx][j];
                    let (q_start, q_end, mass) = ctx.cds_projection(hazards[j], a, b);
                    let t_end = ctx.scale(q_end * p_mid, net_c);
                    let t_net = ctx.scale(mass * p_mid, net_c);
                    if locked {
                        let t_s = ctx.scale(q_start * p_mid, net_c);
                        resets.push_reset(s_j, zcr_i, ctx.scale(h_sj * t_s * s_fx, -sgn));
                        resets.push_reset(s_j, ycr_i, ctx.scale(t_s * s_fx, sgn));
                        dz_cr += h_tj * t_end;
                        dy_cr -= t_end;
                    } else {
                        dz_cr += (h_tj - h_sj) * t_end - h_sj * t_net;
                        dy_cr += t_net;
                    }
                    v_ccy += t_net;
                    dz_c -= ctx.ir_dh(ccy, t_m, m_j) * t_net;
                }
            }
            grad_out[zc_i] += ctx.scale(dz_c * s_fx, sgn);
            grad_out[zcr_i] += ctx.scale(dz_cr * s_fx, sgn);
            grad_out[ycr_i] += ctx.scale(dy_cr * s_fx, sgn);
            if ccy > 0 {
                grad_out[ctx.fx_state_idx(ccy - 1)] += ctx.scale(v_ccy * s_fx, sgn);
            }
        }
        _ => {}
    }
}

/// Exact analytical state gradient $\nabla_{X_k} V_i(t_k, X_k)$ (plus any in-progress reset
/// state derivatives) for every trade in [`CgXvaTradeSpec`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trade_state_grad_ext<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trade: &CgXvaTradeSpec,
    precomp: &TradePrecompEntry<T>,
    eval_idx: usize,
    t_m: f64,
    state: &[T],
    state_at_time: impl FnMut(usize, f64) -> Option<T>,
    trade_idx: usize,
    grad_out: &mut [T],
    resets_out: &mut Vec<TradeResetDeriv<T>>,
) {
    let ctx = ScalarGradCtx { cam, curves };
    let mut sink = ScalarResetSink {
        out: resets_out,
        trade_idx,
        berm_ex: None,
    };
    eval_trade_state_grad_generic(
        &ctx,
        trade,
        precomp,
        eval_idx,
        t_m,
        state,
        state_at_time,
        grad_out,
        &mut sink,
    );
}

/// A discounted exercise mark moves with its own currency's short-rate
/// factor. Foreign conversion cancels the domestic numeraire sensitivity.
pub(super) fn exercise_ir_delta<P: GradPricingOps>(
    ctx: &P,
    pol: &FittedBermudanPolicy,
    j: usize,
    state: &[P::S],
    num: P::S,
) -> P::S {
    let ex = pol.ex_times[j];
    let swap = &pol.ex_swaps[j];
    eval_vanilla_swap_parts(ctx, swap, ex, state, |_, _| None).map_or_else(
        || ctx.zero(),
        |g| (g.dz - ctx.ir_h(swap.ccy_idx, ex) * g.value) / num,
    )
}

pub(super) struct BermudanRisk<T> {
    pub(super) initial: T,
    pub(super) projected: Vec<T>,
}

impl<T: Real> BermudanRisk<T> {
    pub(super) fn fit(
        cam: &CrossAssetModel<T>,
        curves: &[ZeroCurve<T>],
        pol: &FittedBermudanPolicy,
        times: &[f64],
        states: &[T],
        nums: &[T],
    ) -> Self {
        let np = pol.tau_star.len();
        let ctx = ScalarGradCtx { cam, curves };
        let mut delta = vec![T::zero(); np * pol.ex_times.len()];
        for (j, &sk) in pol.ex_sim_indices.iter().enumerate() {
            for p in 0..np {
                let idx = sk * np + p;
                delta[j * np + p] =
                    exercise_ir_delta(&ctx, pol, j, &states[idx * cam.state_dim()..], nums[idx]);
            }
        }
        let targets = |stops: &[Option<usize>]| {
            stops
                .iter()
                .enumerate()
                .map(|(p, j)| j.map_or(T::zero(), |j| delta[j * np + p]))
                .collect::<Vec<_>>()
        };
        let initial = path_mean(&targets(&pol.tau_star), T::from_f64(1. / np as f64));
        let mut projected = vec![T::zero(); np * times.len()];
        for (m, &t) in times.iter().enumerate() {
            let row = &mut projected[m * np..(m + 1) * np];
            if t <= time_tol(0.) {
                row.fill(initial);
            } else if let (Some(proj), Some(stops)) =
                (&pol.exp_projections[m], &pol.exp_tail_stop[m])
            {
                row.copy_from_slice(&proj.project(&targets(stops)));
            }
        }
        Self { initial, projected }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bermudan_state_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    berm_idx: usize,
    pol: &FittedBermudanPolicy,
    m: usize,
    sk: usize,
    p: usize,
    t_m: f64,
    state: &[T],
    berm_mtm_mp: T,
    projected_delta: T,
    state_at_time: impl FnMut(usize, f64) -> Option<T>,
    grad_out: &mut [T],
    resets_out: &mut Vec<TradeResetDeriv<T>>,
) {
    if let Some(j_star) = pol.tau_star[p]
        && pol.ex_sim_indices[j_star] <= sk
    {
        if matches!(pol.settlement, BermudanSettlement::Physical) {
            let ctx = ScalarGradCtx { cam, curves };
            if let Some(g) =
                eval_vanilla_swap_parts(&ctx, &pol.ex_swaps[j_star], t_m, state, state_at_time)
            {
                grad_out[g.zi] += g.dz;
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += g_fx;
                }
                if let Some((rt, r)) = g.dr {
                    resets_out.push(TradeResetDeriv {
                        trade_idx: pol.trade_idx,
                        reset_time: rt,
                        state_idx: g.zi,
                        deriv: r,
                        cashflow: false,
                        berm_ex: Some((berm_idx, j_star)),
                    });
                }
            }
        }
    } else if t_m <= time_tol(0.) || pol.exp_u_hat[m].as_ref().is_some_and(|u| u[p] > 0.) {
        let ccy = pol.ex_swaps[0].ccy_idx;
        grad_out[cam.ir_state_idx(ccy)] += cam.ir[ccy].h(t_m) * berm_mtm_mp + projected_delta;
        if ccy != 0 {
            grad_out[cam.fx_state_idx(ccy - 1)] += berm_mtm_mp;
        }
    }
}

// ===========================================================================
// 3. Pathwise CVA Differential Labels `(Y, Z, CS)` & Shared State-Grad Sweep
// ===========================================================================

/// The CSA opens at the time-zero target. Its mark includes the discounted
/// exercise value under the same frozen policy as the primal valuation.
#[allow(clippy::too_many_arguments)]
pub(super) fn opening_mark_grad<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &[ZeroCurve<T>],
    trades: &[CgXvaTradeSpec],
    precomp: &TradeEvalPrecomp<T>,
    policies: &[FittedBermudanPolicy],
    overlay: Option<&DynamicInfJyOverlay<T>>,
    risk: &[BermudanRisk<T>],
    initial_marks: &[T],
) -> Vec<T> {
    let dim = cam.state_dim();
    let mut grad = vec![T::zero(); dim];
    let mut resets = Vec::new();
    let x = cam.initial_state();
    for (i, tr) in trades.iter().enumerate() {
        eval_trade_state_grad_ext(
            cam,
            curves,
            tr,
            &precomp.entries[i],
            0,
            0.,
            &x,
            |k, _| Some(x[k]),
            i,
            &mut grad,
            &mut resets,
        );
    }
    for r in resets {
        grad[r.state_idx] += r.deriv;
    }
    let z0 = cam.ir_state_idx(0);
    for (pol, r) in policies.iter().zip(risk) {
        let ccy = pol.ex_swaps[0].ccy_idx;
        grad[cam.ir_state_idx(ccy)] += r.initial;
        if ccy != 0 {
            grad[cam.fx_state_idx(ccy - 1)] += initial_marks[pol.trade_idx];
        }
    }
    if let Some(jy) = overlay {
        for tr in &jy.trades {
            let signed = if tr.receive_inflation {
                tr.notional
            } else {
                -tr.notional
            };
            let fixed = (T::one() + tr.fixed_rate).powf(tr.maturity);
            let bond = cam.ir[0].discount_bond(&curves[0], 0., tr.maturity, x[z0]);
            grad[z0] += signed * fixed * bond * cam.ir[0].h(tr.maturity);
        }
    }
    grad
}

/// Forward state-gradient propagation `(grad_v, grad_c, grad_e)` over `k = start_k..nt`
/// shared by portfolio CVA labels, per-trade Euler labels, and Pass-1 SIMD AAD unfolding.
#[allow(clippy::too_many_arguments)]
pub(super) fn propagate_cva_state_grads<T: Real>(
    cam: &CrossAssetModel<T>,
    has_csa: bool,
    csa_lag: usize,
    csa_th: &[T],
    csa_dv: &[f64],
    opening: &[T],
    simple_csa_threshold: Option<f64>,
    v_all: &[T],
    factors: &CvaFactors,
    dv_dx_slice: &[T],
    dv_dx_base: usize,
    resets_all: &[Vec<TradeResetDeriv<T>>],
    trade_filter: Option<usize>,
    inf_jy: Option<(&InfJyPathSim<T>, Option<usize>)>,
    t_now: f64,
    start_k: usize,
    nt: usize,
    np: usize,
    p: usize,
    dim: usize,
    grad_v: &mut [T],
    grad_c: &mut [T],
    grad_e: &mut [T],
) {
    let z0_i = cam.ir_state_idx(0);
    let state_dim = cam.state_dim();
    let prior_real_h = inf_jy.map_or(0., |(sim, _)| {
        if start_k == 0 {
            0.
        } else {
            sim.h_r_exp[start_k - 1]
        }
    });
    for k in start_k..nt {
        let idx_k = k * np + p;
        let carry = factors.carry(start_k, k);
        let dv_off = (dv_dx_base + idx_k) * state_dim;
        let dv_k = &dv_dx_slice[dv_off..dv_off + state_dim];
        let g = &mut grad_v[k * dim..(k + 1) * dim];
        g[..state_dim].copy_from_slice(dv_k);
        g[state_dim..].fill(T::zero());
        for c in 1..carry.len() {
            let spot = dv_k[cam.fx_state_idx(c - 1)];
            if carry[0] != 0. {
                g[z0_i] += T::from_f64(carry[0]) * spot;
            }
            if carry[c] != 0. {
                g[cam.ir_state_idx(c)] += T::from_f64(carry[c]) * spot;
            }
        }
        let gap = &mut grad_e[k * dim..(k + 1) * dim];
        gap.fill(T::zero());
        if let Some((jy, filter)) = inf_jy {
            let (dy, dr) = if let Some(i) = filter {
                let idx = i * nt * np + idx_k;
                (jy.dv_dyi_tr[idx], jy.dv_dzr_neg_tr[idx])
            } else {
                (jy.dv_dyi_all[idx_k], jy.dv_dzr_neg_all[idx_k])
            };
            g[z0_i] += T::from_f64(carry[0]) * dy;
            // Keep the inflation label on the same margin and exposure path as CAM states.
            g[state_dim] = dr + T::from_f64(jy.h_r_exp[k] - prior_real_h) * dy;
            for pay in &jy.payments[idx_k] {
                if filter.is_some_and(|j| j != pay.trade) {
                    continue;
                }
                let mut growth = cam.ir[0].h(factors.times[k]);
                if pay.time >= t_now - time_tol(t_now) {
                    growth = cam.ir[0].h_increment(pay.time, factors.times[k]);
                    gap[z0_i] += cam.ir[0].h_increment(t_now, pay.time) * pay.inflation_leg;
                    gap[state_dim] += T::from_f64(pay.real_h - prior_real_h) * pay.inflation_leg;
                }
                gap[z0_i] += growth * pay.cash;
            }
        }
        for rst in &resets_all[idx_k] {
            if trade_filter.is_some_and(|ti| rst.trade_idx != ti) {
                continue;
            }
            let grad = if rst.cashflow {
                &mut *grad_e
            } else {
                &mut *grad_v
            };
            let rtol = time_tol(rst.reset_time.max(t_now));
            if rst.reset_time >= t_now - rtol {
                grad[k * dim + rst.state_idx] += rst.deriv;
                if rst.reset_time > t_now + rtol
                    && let Some(f_ccy) = factors.fx_ccy_of_state[rst.state_idx]
                {
                    let dh0 = cam.ir[0].h_increment(t_now, rst.reset_time);
                    let dhf = cam.ir[f_ccy].h_increment(t_now, rst.reset_time);
                    grad[k * dim + z0_i] += dh0 * rst.deriv;
                    grad[k * dim + cam.ir_state_idx(f_ccy)] -= dhf * rst.deriv;
                }
            }
        }
    }
    if has_csa {
        for k in start_k..nt {
            let idx_k = k * np + p;
            let th = csa_th[idx_k];
            let dv = T::from_f64(csa_dv[idx_k]);
            let om_th = T::one() - th;
            let has_prev = k > start_k;
            let has_lag = k >= csa_lag && (k - csa_lag) >= start_k;
            for d in 0..dim {
                let mut gc = T::zero();
                if has_prev {
                    gc += om_th * grad_c[(k - 1) * dim + d];
                } else if start_k == 0 && !opening.is_empty() {
                    gc += om_th * opening[d];
                }
                if has_lag {
                    gc += th * dv * grad_v[(k - csa_lag) * dim + d];
                } else if start_k == 0 && !opening.is_empty() {
                    gc += th * opening[d];
                }
                grad_c[k * dim + d] = gc;
                grad_e[k * dim + d] += grad_v[k * dim + d] - gc;
            }
        }
    } else if let Some(h) = simple_csa_threshold {
        for k in start_k..nt {
            let active = v_all[k * np + p].val().abs() <= h;
            for d in 0..dim {
                grad_e[k * dim + d] = if active {
                    grad_v[k * dim + d]
                } else {
                    T::zero()
                };
            }
        }
    } else {
        for k in start_k..nt {
            for d in 0..dim {
                grad_e[k * dim + d] = grad_v[k * dim + d];
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct CvaDiffLabels<T: Real> {
    pub(crate) y: Vec<T>,
    pub(crate) z: Vec<T>,
    pub(crate) cs: Vec<T>,
    pub(crate) z_t0: Vec<T>,
    pub(crate) cs_t0: Vec<T>,
    pub(crate) y_tr: Vec<T>,
    pub(crate) z_tr: Vec<T>,
    pub(crate) cs_tr: Vec<T>,
    pub(crate) jy_grad: Vec<T>,
    pub(crate) jy_grad_t0: Vec<T>,
    pub(crate) jy_grad_tr: Vec<T>,
}

/// In the IR/FX/inflation/credit CAM used here, only log FX has
/// off-diagonal transition terms. Store the two rate loadings per FX
/// row from the actual simulation steps, sharing the domestic loading.
#[derive(Default)]
pub(super) struct CvaFactors {
    times: Vec<f64>,
    pub(super) fx_ccy_of_state: Vec<Option<usize>>,
    pub(super) hc_t: Vec<Vec<f64>>,
    pub(super) hb_t: Vec<Vec<f64>>,
    rates: usize,
    carry: Vec<Vec<f64>>,
}

impl CvaFactors {
    pub(super) fn build<T: Real>(
        cam: &CrossAssetModel<T>,
        grid: &CgSimulationGrid<T>,
        times: &[f64],
        wwr: CgXvaWwrSpec,
    ) -> Self {
        let (nt, dim) = (times.len(), cam.state_dim());
        let mut fx_ccy_of_state = vec![None; dim];
        for f in 0..cam.fx.len() {
            fx_ccy_of_state[cam.fx_state_idx(f)] = Some(f + 1);
        }
        let rates = cam.num_currencies();
        let mut increments = vec![vec![0.; rates]; nt];
        if cam.fx.is_empty() {
            let mut prev = 0.;
            for (dst, &t) in increments.iter_mut().zip(times) {
                dst[0] = cam.ir[0].h_increment(prev, t).val();
                prev = t;
            }
        } else if let Some(prop) = &grid.propagator {
            let mut start = 0;
            for (dst, &end) in increments.iter_mut().zip(&grid.exp_to_sim) {
                for step in &prop.steps()[start..end] {
                    for (c, x) in dst.iter_mut().enumerate() {
                        let row = cam.fx_state_idx(c.saturating_sub(1));
                        *x += step.a_matrix[row * dim + cam.ir_state_idx(c)].val();
                    }
                }
                start = end;
            }
        }
        let mut carry = Vec::with_capacity(nt + 1);
        for e in 0..=nt {
            let mut row = Vec::with_capacity((nt - e) * rates);
            let mut sum = vec![0.; rates];
            for step in &increments[e..] {
                for (s, &v) in sum.iter_mut().zip(step) {
                    *s += v;
                }
                row.extend_from_slice(&sum);
            }
            carry.push(row);
        }
        let credit = |index: Option<usize>| {
            times
                .iter()
                .map(|&t| {
                    let mut h = vec![0.; dim];
                    if let Some(k) = index {
                        let (zi, yi) = cam.cr_state_indices(k);
                        h[zi] = -cam.cr[k].h(t).val();
                        h[yi] = 1.;
                    }
                    h
                })
                .collect()
        };
        Self {
            times: times.to_vec(),
            fx_ccy_of_state,
            hc_t: credit(wwr.cpty_cr_idx),
            hb_t: credit(wwr.own_cr_idx),
            rates,
            carry,
        }
    }

    pub(super) fn carry(&self, start: usize, end: usize) -> &[f64] {
        let offset = (end - start) * self.rates;
        &self.carry[start][offset..offset + self.rates]
    }
}

/// Computes `(Y_{m,p}, Z_{m,p} = grad_{X_m} Y_{m,p}, CS_{m,p,b} = dY_{m,p}/ds_{c,b})` for every
/// exposure step `m = 0..nt` and for `t = 0`, plus per-trade Euler decompositions when requested.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_cva_differential_labels<T: Real>(
    market: &CgXvaMarketInputs<T>,
    options: &DynamicCapitalKvaOptions<T>,
    cam: &CrossAssetModel<T>,
    times: &[f64],
    dts: &[f64],
    fmap: &FactorMappingSchedule<T>,
    factors: &CvaFactors,
    exp_net: &[T],
    v_all: &[T],
    csa_th: &[T],
    csa_dv: &[f64],
    opening: &[T],
    n0: &[T],
    sc: &[T],
    sb: &[T],
    dc: &DefaultIncrements<T>,
    dv_dx_all: &[T],
    resets_all: &[Vec<TradeResetDeriv<T>>],
    inf_jy_sim: Option<&InfJyPathSim<T>>,
    np: usize,
    fallback_weights: &[f64],
    exp_tr: &[T],
    dv_dx_tr: &[T],
) -> CvaDiffLabels<T> {
    let total_tr = fallback_weights.len();
    let (nt, dim) = (times.len(), cam.state_dim());
    let mode = options.capital.smooth_mode;
    let z0_i = cam.ir_state_idx(0);
    let lgdc = market.lgd_counterparty;
    let has_csa = options.csa.is_some();
    let simple_h = market.csa_threshold.map(|h| h.val());

    let count = nt * np;
    let mut y = vec![T::zero(); count];
    let mut z = vec![T::zero(); count * dim];
    let mut cs = vec![T::zero(); count * 5];
    let mut z_t0 = vec![T::zero(); np * dim];
    let mut cs_t0 = vec![T::zero(); np * 5];
    let mut y_tr = vec![T::zero(); total_tr * count];
    let mut z_tr = vec![T::zero(); total_tr * count * dim];
    let mut cs_tr = vec![T::zero(); total_tr * count * 5];
    let jy = usize::from(inf_jy_sim.is_some());
    let mut jy_grad = vec![T::zero(); jy * count];
    let mut jy_grad_t0 = vec![T::zero(); jy * np];
    let mut jy_grad_tr = vec![T::zero(); jy * total_tr * count];
    let base_trades = total_tr.saturating_sub(inf_jy_sim.map_or(0, |s| s.t0_per_trade.len()));

    let CvaFactors { hc_t, hb_t, .. } = factors;
    let csa_lag = options.csa.as_ref().map_or(0, |c| c.mpor_steps);
    let width = dim + jy;
    let mut grad_v = vec![T::zero(); nt * width];
    let mut grad_c = grad_v.clone();
    let mut grad_e = grad_v.clone();
    let mut g = vec![T::zero(); width];
    let mut positive = vec![T::zero(); nt];
    let mut weights = vec![(T::zero(), T::zero()); nt];
    let mut shares = vec![T::zero(); nt * total_tr];
    let mut credit = vec![
        T::zero();
        if options.wwr.cpty_cr_idx.is_some() {
            nt * dim
        } else {
            0
        }
    ];
    for p in 0..np {
        // Amounts, slopes and credit weights are independent of the
        // conditioning date. Retain date order when summing each tail.
        for k in 0..nt {
            if dts[k] <= 0. {
                continue;
            }
            let i = k * np + p;
            let (ep, dep, _) = spos_mode(exp_net[i], mode);
            positive[k] = ep;
            let sb_prev = if k == 0 { T::one() } else { sb[i - np] };
            let weight = lgdc * sb_prev * dc.at(k, i) / n0[i];
            weights[k] = (weight, weight * dep);
            if !credit.is_empty() {
                for d in 0..dim {
                    let prev = if k == 0 {
                        T::zero()
                    } else {
                        sc[i - np] * T::from_f64(hc_t[k - 1][d])
                    };
                    credit[k * dim + d] = prev - sc[i] * T::from_f64(hc_t[k][d]);
                }
            }
            if total_tr > 0 && k > 0 {
                for ti in 0..total_tr {
                    let part = dep * exp_tr[ti * count + i];
                    shares[k * total_tr + ti] = part;
                }
                enforce_euler_sum(&mut shares, 1, k * total_tr, ep, fallback_weights);
            }
        }

        // e=0 is the opening snapshot. e>0 conditions on times[e-1].
        for (e, omega) in fmap
            .cr_omega
            .iter()
            .enumerate()
            .take(nt)
            .skip(usize::from(!options.record_t0_snapshot))
        {
            let at = e.checked_sub(1);
            let now = at.map_or(0., |m| times[m]);
            let (num, joint) = at.map_or((T::one(), T::one()), |m| {
                let i = m * np + p;
                (n0[i], sc[i] * sb[i])
            });
            let condition = conditional_amount(num, joint);
            let n_parts = if e == 0 { 0 } else { total_tr };
            for trade in std::iter::once(None).chain((0..n_parts).map(Some)) {
                let jy_trade = match trade {
                    None => inf_jy_sim.map(|sim| (sim, None)),
                    Some(i) if i >= base_trades => {
                        inf_jy_sim.map(|sim| (sim, Some(i - base_trades)))
                    }
                    Some(_) => None,
                };
                propagate_cva_state_grads(
                    cam,
                    has_csa,
                    csa_lag,
                    csa_th,
                    csa_dv,
                    opening,
                    simple_h,
                    v_all,
                    factors,
                    if trade.is_some() { dv_dx_tr } else { dv_dx_all },
                    trade.unwrap_or(0) * count,
                    resets_all,
                    trade,
                    jy_trade,
                    now,
                    e,
                    nt,
                    np,
                    p,
                    width,
                    &mut grad_v,
                    &mut grad_c,
                    &mut grad_e,
                );
                let mut amount = T::zero();
                g.fill(T::zero());
                let mut spread = [T::zero(); 5];
                for k in e..nt {
                    if dts[k] <= 0. {
                        continue;
                    }
                    let i = k * np + p;
                    let ep = trade.map_or_else(|| positive[k], |ti| shares[k * total_tr + ti]);
                    let (sc_prev, sb_prev) = if k == 0 {
                        (T::one(), T::one())
                    } else {
                        (sc[i - np], sb[i - np])
                    };
                    let (weight, slope) = weights[k];
                    let cash = weight * ep;
                    amount += cash;
                    for d in 0..width {
                        g[d] += slope * grad_e[k * width + d];
                    }
                    // Differentiate N(now)/N(k) as one ratio even when H has saturated.
                    g[z0_i] -= cash * T::from_f64(factors.carry(e, k)[0]);
                    if !credit.is_empty() {
                        let base = lgdc * sb_prev * ep / n0[i];
                        for d in 0..dim {
                            g[d] += base * credit[k * dim + d];
                        }
                    }
                    if options.wwr.own_cr_idx.is_some() && k > 0 {
                        for d in 0..dim {
                            g[d] += cash * T::from_f64(hb_t[k - 1][d]);
                        }
                    }
                    let prev = if k > e { omega[k - 1] } else { [0.; 5] };
                    let scale = (sb_prev / n0[i]) * ep;
                    for b in 0..5 {
                        spread[b] += scale
                            * (T::from_f64(omega[k][b]) * sc[i] - T::from_f64(prev[b]) * sc_prev);
                    }
                }
                let Some(m) = at else {
                    z_t0[p * dim..(p + 1) * dim].copy_from_slice(&g[..dim]);
                    cs_t0[p * 5..(p + 1) * 5].copy_from_slice(&spread);
                    if jy != 0 {
                        jy_grad_t0[p] = g[dim];
                    }
                    continue;
                };
                let idx = trade.unwrap_or(0) * count + m * np + p;
                let (values, states, spreads, inflation) = if trade.is_some() {
                    (&mut y_tr, &mut z_tr, &mut cs_tr, &mut jy_grad_tr)
                } else {
                    (&mut y, &mut z, &mut cs, &mut jy_grad)
                };
                values[idx] = condition(amount);
                for d in 0..dim {
                    let boundary = -hc_t[m][d] - hb_t[m][d];
                    states[idx * dim + d] = condition(g[d] + amount * T::from_f64(boundary));
                }
                for b in 0..5 {
                    spreads[idx * 5 + b] = condition(spread[b]);
                }
                if jy != 0 {
                    inflation[idx] = condition(g[dim]);
                }
            }
            if let Some(m) = at
                && total_tr > 0
            {
                for d in 0..dim {
                    let idx = (m * np + p) * dim + d;
                    enforce_euler_sum(&mut z_tr, count * dim, idx, z[idx], fallback_weights);
                }
            }
        }
    }

    CvaDiffLabels {
        y,
        z,
        cs,
        z_t0,
        cs_t0,
        y_tr,
        z_tr,
        cs_tr,
        jy_grad,
        jy_grad_t0,
        jy_grad_tr,
    }
}

// ===========================================================================
// 4. 8-Lane SIMD (`TapeVar8`) Trade State Gradient Entry Points
// ===========================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_berm_physical_state_grad_simd_step(
    pricing: &SimdPricingCtx<'_>,
    berm_policies: &[FittedBermudanPolicy],
    sim_k: usize,
    base_path: usize,
    valid_lanes: usize,
    t_m: f64,
    state: &[TapeVar8],
    mut state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
    grad_out: &mut [TapeVar8],
    berm_reset_out: &mut [TapeVar8],
    berm_reset_cursor: &mut usize,
) {
    if berm_policies.is_empty() {
        return;
    }
    for pol in berm_policies {
        if !matches!(pol.settlement, BermudanSettlement::Physical) {
            continue;
        }
        for j in 0..pol.ex_times.len() {
            if pol.ex_sim_indices[j] > sim_k {
                continue;
            }
            let swap_j = &pol.ex_swaps[j];
            let has_rst = vanilla_swap_active_reset_time(swap_j, t_m).is_some();
            let slot_idx = if has_rst {
                let s = *berm_reset_cursor;
                *berm_reset_cursor += 1;
                Some(s)
            } else {
                None
            };
            let mut cond_arr = [-1.0_f64; 8];
            let mut any_lane = false;
            for (lane, cond_slot) in cond_arr.iter_mut().enumerate().take(valid_lanes) {
                if pol.tau_star[base_path + lane] == Some(j) {
                    *cond_slot = 1.0;
                    any_lane = true;
                }
            }
            if any_lane
                && let Some(g) =
                    eval_vanilla_swap_parts(pricing, swap_j, t_m, state, &mut state_at_time)
            {
                let cond_mask = TapeVar8::from_array(cond_arr);
                grad_out[g.zi] += cond_mask.select_ge_zero(g.dz, TapeVar8::zero());
                if let Some((fx_i, g_fx)) = g.dfx {
                    grad_out[fx_i] += cond_mask.select_ge_zero(g_fx, TapeVar8::zero());
                }
                if let (Some((_, r)), Some(si)) = (g.dr, slot_idx)
                    && si < berm_reset_out.len()
                {
                    berm_reset_out[si] = cond_mask.select_ge_zero(r, TapeVar8::zero());
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_trade_state_grad_simd(
    p: &SimdPricingCtx<'_>,
    trade: &CgXvaTradeSpec,
    ti: usize,
    eval_idx: usize,
    t_m: f64,
    state: &[TapeVar8],
    state_at_time: impl FnMut(usize, f64) -> Option<TapeVar8>,
    grad_out: &mut [TapeVar8],
    resets_out: &mut Vec<TapeVar8>,
) {
    eval_trade_state_grad_generic(
        p,
        trade,
        &p.precomp.entries[ti],
        eval_idx,
        t_m,
        state,
        state_at_time,
        grad_out,
        resets_out,
    );
}
