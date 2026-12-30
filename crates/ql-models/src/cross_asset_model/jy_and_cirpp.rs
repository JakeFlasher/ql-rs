//! Jarrow–Yildirim 2-factor inflation (`InfJyComponent`), Brigo–Mercurio / ORE shifted CIR++
//! stochastic credit (`CrCirppComponent`), and cross-asset projection (`ProjectedCrossAssetModel`).

use super::heston_sv::{
    HestonQeMoments, smooth_cir_qe, smooth_quintic, smooth_softplus, smooth_upper_bound,
};
use super::lgm1f::merge_sorted_knots;
use super::{
    CamResult, ComSchwartzComponent, CrLgm1fComponent, CrossAssetCurveProvider,
    CrossAssetError as E, CrossAssetModel, CrossAssetStepPropagator, EqBsComponent, FxBsComponent,
    InfDkComponent, IrLgm1fParametrization, cfin, cnneg, cpos, cwin, integrate_arr,
    integrate_piecewise_1d, pivoted_cholesky_psd, req,
};
use crate::cir_and_ghw::{CirOptionFlow, CirShortRateParams, jamshidian_cir_bond_option};
use ql_ad::{Dual, Real, TapeScope, try_ift_lift_1d_iterated};
use ql_curves::YieldTermStructure;
use ql_math::{brent_solve, cir_riccati};
use ql_vol::{
    bachelier_price, black76_undiscounted, black76_with_difference, implied_black_vol,
    implied_black_with_difference, implied_normal_vol,
};

fn cal_err<Err>(step: usize, reason: &'static str) -> impl FnOnce(Err) -> E {
    move |_| E::CalibrationFailed { step, reason }
}

// =============================================================================
// 1. Jarrow–Yildirim 2-Factor Inflation (`InfJyComponent<T>`)
// =============================================================================

/// Exact Gaussian transition kernel on $[t_0, t_1]$ for $(z_n, z_r, y_I)$ under $\mathbb{Q}^{N_0}$:
/// $X(t_1) = A X(t_0) + m + L \xi$, $\xi \sim \mathcal{N}(0, I_3)$, $L L^\top = C$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InfJyStep<T: Real = f64> {
    pub t_start: f64,
    pub t_end: f64,
    pub active_rank: usize,
    pub a_matrix: [[T; 3]; 3],
    pub drift: [T; 3],
    pub covariance: [[T; 3]; 3],
    pub diffusion_sqrt: [[T; 3]; 3],
}

impl<T: Real> InfJyStep<T> {
    /// Conditional step mean vector $A X(t_0) + m$.
    pub fn mean_given(&self, s: [T; 3]) -> [T; 3] {
        std::array::from_fn(|r| {
            let a = self.a_matrix[r];
            self.drift[r] + a[0] * s[0] + a[1] * s[1] + a[2] * s[2]
        })
    }

    /// Advances `state` $= [z_n(t_0), z_r(t_0), y_I(t_0)]$ over $[t_0, t_1]$ using standard normals.
    pub fn advance(&self, state: [T; 3], normals: [T; 3]) -> [T; 3] {
        let mut out = self.mean_given(state);
        for (row, l) in out.iter_mut().zip(&self.diffusion_sqrt) {
            for c in 0..self.active_rank {
                *row += l[c] * normals[c];
            }
        }
        out
    }
}

/// Market quote convention for JY ZCIIS and YoY inflation caplet/floorlet calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JyInflationOptionQuoteKind<T: Real = f64> {
    BlackVol(T),
    NormalVol(T),
    Price(T),
}

/// Zero-coupon inflation caplet/floorlet calibration quote at `maturity > 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JyZciisOptionQuote<T: Real = f64> {
    pub maturity: f64,
    pub strike_rate: Option<T>,
    pub is_cap: bool,
    pub quote: JyInflationOptionQuoteKind<T>,
}

/// Year-on-year inflation caplet/floorlet calibration quote on $[S, T]$ ($0 \le S < T$).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JyYoyOptionQuote<T: Real = f64> {
    pub start: f64,
    pub end: f64,
    pub strike_rate: Option<T>,
    pub is_cap: bool,
    pub quote: JyInflationOptionQuoteKind<T>,
}

type Strip<T> = (f64, f64, Option<T>, bool, JyInflationOptionQuoteKind<T>);

fn yoy_res<U: Real>(
    s: U,
    tk: f64,
    dt: f64,
    c: [U; 5],
    k_opt: Option<U>,
    cap: bool,
    norm: bool,
) -> U {
    let exposure = s + c[1];
    let var = c[0] + exposure * exposure * dt;
    let vol = if var.val() > 0.0 {
        (var / tk).sqrt()
    } else {
        U::zero()
    };
    let log_fwd = c[2] + c[3] * s;
    let log_k = k_opt.unwrap_or(log_fwd);
    let gap = exp_spread(log_fwd, log_k);
    let t = U::from_f64(tk);
    // For a normal quote both models have the same intrinsic value.
    let side = if norm { gap.val() <= 0. } else { cap };
    let tp = if norm {
        bachelier_price(gap, U::zero(), c[4], t, U::one(), side)
    } else {
        c[4]
    };
    black76_with_difference(log_fwd.exp(), log_k.exp(), gap, vol, t, side) - tp
}

fn log_compound<T: Real>(rate: T, tenor: f64) -> CamResult<T> {
    cpos(T::one() + rate, "inflation strike > -1")?;
    cfin(rate.ln_1p() * tenor, "inflation log strike")
}

// exp(a)-exp(b), including spreads smaller than an ulp of either level.
fn exp_spread<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        -a.exp() * (b - a).exp_m1()
    } else {
        b.exp() * (a - b).exp_m1()
    }
}

/// Jarrow–Yildirim (`INF-JY`) 2-factor inflation model coupled with a domestic nominal
/// [`IrLgm1fParametrization`].
///
/// State vector under $\mathbb{Q}^{N_0}$ is $[z_n(t), z_r(t), y_I(t)]^\top$ with $X(0) = 0$ and
/// $I(t; y_I) = I_0 \exp(y_I)$. Correlation ordering is `(nominal IR, real IR, spot CPI)`.
#[derive(Clone, Debug, PartialEq)]
pub struct InfJyComponent<T: Real = f64> {
    nominal_ir: IrLgm1fParametrization<T>,
    real_ir: IrLgm1fParametrization<T>,
    cpi_index: FxBsComponent<T>,
    rho_nom_real: T,
    rho_nom_cpi: T,
    rho_real_cpi: T,
}

impl<T: Real> InfJyComponent<T> {
    /// Validated constructor with piecewise-constant $\sigma_I(t)$ and PSD $3\times 3$ correlation block.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        nominal_ir: IrLgm1fParametrization<T>,
        real_ir: IrLgm1fParametrization<T>,
        base_cpi: T,
        cpi_vol_times: Vec<f64>,
        cpi_vols: Vec<T>,
        rho_nom_real: T,
        rho_nom_cpi: T,
        rho_real_cpi: T,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            let cpi_index = FxBsComponent::piecewise(base_cpi, cpi_vol_times, cpi_vols)?;
            super::calibration::validate_fx_correlations(rho_nom_real, rho_nom_cpi, rho_real_cpi)?;
            Ok(Self {
                nominal_ir,
                real_ir,
                cpi_index,
                rho_nom_real,
                rho_nom_cpi,
                rho_real_cpi,
            })
        })
    }

    /// Convenience constructor with constant spot CPI volatility $\sigma_I \ge 0$.
    pub fn constant_cpi_vol(
        nominal_ir: IrLgm1fParametrization<T>,
        real_ir: IrLgm1fParametrization<T>,
        base_cpi: T,
        cpi_vol: T,
        rho_nom_real: T,
        rho_nom_cpi: T,
        rho_real_cpi: T,
    ) -> CamResult<Self> {
        Self::try_new(
            nominal_ir,
            real_ir,
            base_cpi,
            Vec::new(),
            vec![cpi_vol],
            rho_nom_real,
            rho_nom_cpi,
            rho_real_cpi,
        )
    }

    pub fn nominal_ir(&self) -> &IrLgm1fParametrization<T> {
        &self.nominal_ir
    }
    pub fn real_ir(&self) -> &IrLgm1fParametrization<T> {
        &self.real_ir
    }
    pub fn base_cpi(&self) -> T {
        self.cpi_index.spot0()
    }
    pub fn cpi_vol_knot_times(&self) -> &[f64] {
        self.cpi_index.knot_times()
    }
    pub fn cpi_vols(&self) -> &[T] {
        self.cpi_index.vols()
    }
    pub fn sigma_cpi(&self, t: f64) -> T {
        self.cpi_index.sigma(t)
    }
    pub fn cpi_variance(&self, t: f64) -> T {
        self.cpi_index.variance(t)
    }

    pub fn correlation_matrix(&self) -> [[T; 3]; 3] {
        let o = T::one();
        [
            [o, self.rho_nom_real, self.rho_nom_cpi],
            [self.rho_nom_real, o, self.rho_real_cpi],
            [self.rho_nom_cpi, self.rho_real_cpi, o],
        ]
    }

    fn knots(&self) -> Vec<f64> {
        super::calibration::collect_cc_lgm_fx_knots(
            &self.nominal_ir,
            &self.real_ir,
            self.cpi_index.knot_times(),
        )
    }

    fn max_rate(&self) -> f64 {
        super::calibration::max_pair_rate_scale(&self.nominal_ir, &self.real_ir)
    }

    /// Instantaneous deterministic drift $\gamma_r(u)$ of $z_r(u)$ under $\mathbb{Q}^{N_0}$.
    pub fn real_rate_drift(&self, u: f64) -> T {
        let (hn, an) = (self.nominal_ir.h(u), self.nominal_ir.alpha(u));
        let (hr, ar) = (self.real_ir.h(u), self.real_ir.alpha(u));
        -hr * ar * ar + self.rho_nom_real * hn * an * ar
            - self.rho_real_cpi * ar * self.sigma_cpi(u)
    }

    fn rate_projection(&self, start: f64, end: f64) -> Option<super::HwProjection<T>> {
        super::HwProjection::fx(
            (&self.nominal_ir, self.rho_nom_cpi, T::zero()),
            (&self.real_ir, self.rho_real_cpi, T::zero()),
            self.rho_nom_real,
            start,
            end,
        )
    }

    fn strip_projection(
        &self,
        a: f64,
        b: f64,
        maturity: f64,
        knots: &[f64],
        rate: f64,
    ) -> super::HwMoments<T> {
        if let Some(hw) = self.rate_projection(a, maturity) {
            return hw.moments(a, b);
        }
        let nominal = self.nominal_ir.bond_loading(maturity);
        let real = self.real_ir.bond_loading(maturity);
        let project = |d: T, f: T| self.rho_nom_cpi * d - self.rho_real_cpi * f;
        let u = super::IntegrationNode::exact(a);
        let base = project(nominal(u), real(u));
        let [mean, second] = integrate_arr(a, b, knots, rate, b - a, |u| {
            let (d, f) = (nominal(u), real(u));
            let x = project(d, f) - base;
            let residual =
                super::fx_residual(d, f, self.rho_nom_real, self.rho_nom_cpi, self.rho_real_cpi);
            [x, residual + x * x]
        });
        super::HwMoments {
            spot: base + mean,
            spot_low: 0.,
            var: T::zero(),
            drift: T::zero(),
            residual: second - mean * mean,
        }
    }

    fn quote_var(
        q: JyInflationOptionQuoteKind<T>,
        log_fwd: T,
        log_k: T,
        df: T,
        exp: f64,
        cap: bool,
        step: usize,
    ) -> CamResult<T> {
        let t = T::from_f64(exp);
        let gap = exp_spread(log_fwd, log_k);
        let cap = if matches!(q, JyInflationOptionQuoteKind::NormalVol(_)) {
            gap.val() <= 0.
        } else {
            cap
        };
        let und = match q {
            JyInflationOptionQuoteKind::BlackVol(v) => {
                let v = cpos(v, "Black vol > 0")?;
                return Ok(v * v * exp);
            }
            JyInflationOptionQuoteKind::NormalVol(v) => {
                bachelier_price(gap, T::zero(), cpos(v, "Normal vol > 0")?, t, T::one(), cap)
            }
            JyInflationOptionQuoteKind::Price(pv) => cpos(pv, "quote price > 0")? / df,
        };
        let bv = implied_black_with_difference(log_fwd.exp(), log_k.exp(), gap, t, und, cap)
            .map_err(cal_err(step, "Black vol"))?;
        Ok(bv * bv * exp)
    }

    /// Exact step transition kernel `(A, m, C, L)` over $[t_0, t_1]$ for $(z_n, z_r, y_I)$
    /// under $\mathbb{Q}^{N_0}$ via piecewise 16-point Gauss–Legendre quadrature.
    pub fn step_kernel(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t0: f64,
        t1: f64,
    ) -> CamResult<InfJyStep<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, t1, false, "JY step_kernel requires 0 <= t0 <= t1")?;
            let pn0 = cpos(nom.discount_factor(t0), "nom DF")?;
            let pn1 = cpos(nom.discount_factor(t1), "nom DF")?;
            let pr0 = cpos(real.discount_factor(t0), "real DF")?;
            let pr1 = cpos(real.discount_factor(t1), "real DF")?;
            let (z, o) = (T::zero(), T::one());
            if t1 == t0 {
                let a_matrix = [[o, z, z], [z, o, z], [z, z, o]];
                let z3 = [[z; 3]; 3];
                return Ok(InfJyStep {
                    t_start: t0,
                    t_end: t1,
                    active_rank: 0,
                    a_matrix,
                    drift: [z; 3],
                    covariance: z3,
                    diffusion_sqrt: z3,
                });
            }

            let (nir, rir) = (&self.nominal_ir, &self.real_ir);
            let (n, r) = (nir.interval(t0, t1), rir.interval(t0, t1));
            let a_matrix = [[o, z, z], [z, o, z], [n.dh, -r.dh, o]];
            let (rnr, rni, rri) = (self.rho_nom_real, self.rho_nom_cpi, self.rho_real_cpi);
            let (nominal, real_loading) = (nir.bond_loading(t1), rir.bond_loading(t1));
            let [c01, c02, c12, c22] =
                integrate_arr(t0, t1, &self.knots(), self.max_rate(), 1., |node| {
                    let u = node.time;
                    let (an, ar, si) = (nir.alpha(u), rir.alpha(u), self.sigma_cpi(u));
                    let (gn, gr) = (nominal(node), real_loading(node));
                    [
                        rnr * an * ar,
                        an * (gn - rnr * gr + rni * si),
                        ar * (rnr * gn - gr + rri * si),
                        super::rate_spread_variance(gn, gr, rnr)
                            + si * si
                            + si * (rni * gn - rri * gr) * 2.0,
                    ]
                });
            let c11 = rir.zeta_increment(t0, t1);
            let m_zr = n.h_end * c01 - r.h_end * c11 - c12;
            let carry = ql_curves::log_discount_ratio(nom, t0, pn0, t1, pn1)
                - ql_curves::log_discount_ratio(real, t0, pr0, t1, pr1);
            let m_y = super::fx_step_drift(carry, &n, &r, c02, c22);
            cfin(m_y, "JY CPI step drift")?;
            cfin(m_zr, "JY real-rate step drift")?;
            let c00 = nir.zeta_increment(t0, t1);
            let (l, active_rank) =
                pivoted_cholesky_psd(&[c00, c01, c02, c01, c11, c12, c02, c12, c22], 3)?;
            Ok(InfJyStep {
                t_start: t0,
                t_end: t1,
                active_rank,
                a_matrix,
                drift: [z, m_zr, m_y],
                covariance: [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]],
                diffusion_sqrt: [[l[0], l[1], l[2]], [l[3], l[4], l[5]], [l[6], l[7], l[8]]],
            })
        })
    }

    /// Exact conditional mean vector and $3\times 3$ covariance matrix over $[t_0, t_1]$.
    pub fn step_mean_and_covariance(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t0: f64,
        t1: f64,
        state0: [T; 3],
    ) -> CamResult<([T; 3], [[T; 3]; 3])> {
        TapeScope::rollback_on_err(|| {
            for &x in &state0 {
                cfin(x, "JY state0")?;
            }
            let step = self.step_kernel(nom, real, t0, t1)?;
            let mean = step.mean_given(state0);
            for &x in &mean {
                cfin(x, "JY conditional mean")?;
            }
            Ok((mean, step.covariance))
        })
    }

    /// Conditional CPI spot $I(t; y_I) = I_0 \exp(y_I)$.
    pub fn cpi_spot(&self, y_cpi: T) -> T {
        self.base_cpi() * y_cpi.exp()
    }

    /// Conditional forward CPI $I(t, T \mid z_n, z_r, y_I) = I(t; y_I)\frac{P_r(t, T \mid z_r)}{P_n(t, T \mid z_n)}$.
    pub fn forward_cpi(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        state: [T; 3],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let growth = self.log_growth(nom, real, t, t, big_t, [state[0], state[1]])?;
            let log_ratio = cfin(state[2], "JY y_cpi")? + growth;
            cpos(self.base_cpi() * log_ratio.exp(), "JY forward CPI")
        })
    }

    /// Fair zero-coupon inflation swap (`ZCIIS`) annual rate $(I(t, T)/I_0)^{1/T} - 1$.
    pub fn zciis_fair_rate(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t: f64,
        maturity: f64,
        state: [T; 3],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, maturity, true, "ZCIIS maturity > 0")?;
            let growth = self.log_growth(nom, real, t, t, maturity, [state[0], state[1]])?;
            cfin(
                ((cfin(state[2], "JY y_cpi")? + growth) / maturity).exp_m1(),
                "ZCIIS fair rate",
            )
        })
    }

    /// Zero-coupon inflation swap (`ZCIIS`) NPV at $t \in [0, T]$ exchanging $I(T)/I_0 - 1$ vs $(1 + K)^T - 1$.
    #[allow(clippy::too_many_arguments)]
    pub fn zciis_npv(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t: f64,
        maturity: f64,
        fixed_rate: T,
        notional: T,
        receive_inflation: bool,
        state: [T; 3],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, maturity, true, "ZCIIS maturity > 0")?;
            let strike = log_compound(fixed_rate, maturity)?;
            let pn = self
                .nominal_ir
                .try_discount_bond(nom, t, maturity, state[0])?;
            let growth = self.log_growth(nom, real, t, t, maturity, [state[0], state[1]])?;
            let gap = exp_spread(cfin(state[2], "y_cpi")? + growth, strike);
            let pv = cfin(notional, "notional")? * pn * gap;
            cfin(if receive_inflation { pv } else { -pv }, "ZCIIS NPV")
        })
    }

    // Pre-fixing variance and affine convexity coefficients on one CPI strip.
    fn prefix(&self, a: f64, b: f64, s: f64, big_t: f64, knots: &[f64]) -> [T; 3] {
        let integrand = |d, f, dn, fr| {
            [
                super::rate_spread_variance(d, f, self.rho_nom_real),
                -f * (fr - self.rho_nom_real * dn),
                f * self.rho_real_cpi,
            ]
        };
        if let Some(hw) = self.rate_projection(a, big_t) {
            let mut terms = [T::zero(); 3];
            hw.integrate(b - a, |u, remaining, w| {
                let elapsed = (s - b) + remaining;
                let (d, f) = hw.delayed_loadings(s, elapsed);
                let (dn, fr) = hw.loadings(a, u, elapsed);
                for (total, val) in terms.iter_mut().zip(integrand(d, f, dn, fr)) {
                    *total += val * w;
                }
            });
            return terms;
        }
        let (nir, rir) = (&self.nominal_ir, &self.real_ir);
        let (dh_n, dh_r) = (nir.h_increment(s, big_t), rir.h_increment(s, big_t));
        let (n, r) = (nir.bond_loading(s), rir.bond_loading(s));
        integrate_arr(a, b, knots, self.max_rate(), 1., |u| {
            integrand(
                dh_n * nir.alpha(u.time),
                dh_r * rir.alpha(u.time),
                n(u),
                r(u),
            )
        })
    }

    /// Exact Gaussian JY YoY convexity adjustment exponent $C(t; S, T)$ for $0 \le t \le S \le T$.
    pub fn yoy_convexity_exponent(&self, t: f64, s: f64, big_t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t, s, false, "YoY 0 <= t <= S <= T")?;
            cwin(s, big_t, false, "YoY 0 <= t <= S <= T")?;
            if s == t || big_t == s {
                return Ok(T::zero());
            }
            let knots = merge_sorted_knots(self.nominal_ir.knot_times(), self.real_ir.knot_times());
            let mut a = t;
            let mut convexity = T::zero();
            for b in self
                .cpi_vol_knot_times()
                .iter()
                .copied()
                .filter(|&x| x > t && x < s)
                .chain([s])
            {
                let [_, base, slope] = self.prefix(a, b, s, big_t, &knots);
                convexity += base + slope * self.sigma_cpi(a);
                a = b;
            }
            cfin(convexity, "YoY convexity")
        })
    }

    fn log_growth(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t: f64,
        s: f64,
        big_t: f64,
        state: [T; 2],
    ) -> CamResult<T> {
        let c = self.yoy_convexity_exponent(t, s, big_t)?;
        let n = self.nominal_ir.conditional_log_growth(
            nom,
            t,
            cfin(state[0], "nominal state")?,
            s,
            big_t,
        )?;
        let r = self.real_ir.conditional_log_growth(
            real,
            t,
            cfin(state[1], "real state")?,
            s,
            big_t,
        )?;
        cfin(n - r + c, "JY log forward growth")
    }

    /// Exact YoY swaplet forward ratio $\mathbb{E}_t^{\mathbb{Q}^T}[I(T)/I(S)]$ for $0 \le t \le S \le T$.
    pub fn yoy_forward_ratio(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t: f64,
        s: f64,
        big_t: f64,
        state_ir: [T; 2],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cpos(
                self.log_growth(nom, real, t, s, big_t, state_ir)?.exp(),
                "YoY forward ratio",
            )
        })
    }

    /// Year-on-year inflation swaplet NPV exchanging $I(T)/I(S) - 1$ against `fixed_rate`.
    #[allow(clippy::too_many_arguments)]
    pub fn yoy_swaplet_npv(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        t: f64,
        s: f64,
        big_t: f64,
        accrual: f64,
        fixed_rate: T,
        notional: T,
        receive_inflation: bool,
        state_ir: [T; 2],
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, accrual, true, "YoY accrual > 0")?;
            let pn_t = self
                .nominal_ir
                .try_discount_bond(nom, t, big_t, state_ir[0])?;
            let growth = self.log_growth(nom, real, t, s, big_t, state_ir)?;
            let diff = growth.exp_m1() - cfin(fixed_rate, "fixed_rate")?;
            let pv = cfin(notional, "notional")? * accrual * pn_t * diff;
            cfin(if receive_inflation { pv } else { -pv }, "YoY swaplet NPV")
        })
    }

    /// Total log-variance $V_{\mathrm{YoY}}(S, T) = \mathrm{Var}^{\mathbb{Q}^T}[\ln(I(T)/I(S))]$ ($0 \le S < T$).
    pub fn yoy_option_variance(&self, s: f64, big_t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(s, big_t, true, "YoY option requires 0 <= S < T")?;
            let (nir, rir) = (&self.nominal_ir, &self.real_ir);
            let (knots, rate) = (self.knots(), self.max_rate());
            let pre = if s > 0. {
                self.prefix(0., s, s, big_t, &knots)[0]
            } else {
                T::zero()
            };
            let fx = super::AnalyticCcLgmFxOptionEngine {
                ir_dom: nir,
                ir_for: rir,
                fx: &self.cpi_index,
                rho_dom_for: self.rho_nom_real,
                rho_dom_fx: self.rho_nom_cpi,
                rho_for_fx: self.rho_real_cpi,
            };
            if let Some(post) = super::hw_fx_variance(&fx, s, big_t) {
                return super::checked_variance(pre + post);
            }
            let (nominal, real) = (nir.bond_loading(big_t), rir.bond_loading(big_t));
            let post = integrate_piecewise_1d(s, big_t, &knots, rate, |u| {
                let (gn, gr) = (nominal(u), real(u));
                super::rate_spread_variance(gn, gr, self.rho_nom_real)
                    + self.sigma_cpi(u.time)
                        * (self.rho_nom_cpi * gn - self.rho_real_cpi * gr)
                        * 2.0
            });
            super::checked_variance(pre + self.cpi_index.variance_between(s, big_t) + post)
        })
    }

    /// Total log-variance $V_{\mathrm{ZC}}(0, T) = \mathrm{Var}^{\mathbb{Q}^T}[\ln(I(T)/I_0)]$.
    pub fn zciis_option_variance(&self, maturity: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, maturity, false, "ZCIIS maturity >= 0")?;
            if maturity == 0.0 {
                Ok(T::zero())
            } else {
                self.yoy_option_variance(0.0, maturity)
            }
        })
    }

    /// Annualized Black76 lognormal volatility $\sqrt{V_{\mathrm{ZC}}(0, T)/T}$ on $I(T)/I_0$.
    pub fn zciis_option_black_vol(&self, maturity: f64) -> CamResult<T> {
        self.yoy_option_black_vol(0.0, maturity)
    }

    /// Annualized Black76 lognormal volatility $\sqrt{V_{\mathrm{YoY}}(S, T)/T}$ on $I(T)/I(S)$.
    pub fn yoy_option_black_vol(&self, s: f64, big_t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let var = self.yoy_option_variance(s, big_t)?;
            if var.val() > 0.0 {
                return cfin((var / big_t).sqrt(), "YoY Black volatility");
            }
            let ir0 = |ir: &IrLgm1fParametrization<T>| {
                let z = ir.zeta(big_t);
                z.val() == 0.0 && !z.has_nonzero_derivative_lanes()
            };
            let kt = self.cpi_vol_knot_times();
            let same_seg = kt.partition_point(|&t| t <= s) == kt.partition_point(|&t| t < big_t);
            Ok(if same_seg && ir0(&self.nominal_ir) && ir0(&self.real_ir) {
                self.sigma_cpi(s) * ((big_t - s) / big_t).sqrt()
            } else {
                T::zero()
            })
        })
    }

    fn option_eval(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        s: f64,
        t: f64,
        log_strike: T,
        cap: bool,
    ) -> CamResult<(T, T, T)> {
        let log_fwd = self.log_growth(nom, real, 0., s, t, [T::zero(); 2])?;
        let pn = cpos(nom.discount_factor(t), "nom DF")?;
        let fwd = cpos(log_fwd.exp(), "JY forward")?;
        let k = cpos(log_strike.exp(), "JY strike")?;
        let gap = exp_spread(log_fwd, log_strike);
        let vol = self.yoy_option_black_vol(s, t)?;
        let und = black76_with_difference(fwd, k, gap, vol, T::from_f64(t), cap);
        Ok((pn, gap, cfin(und, "inflation option price")?))
    }

    /// Analytic JY ZCIIS caplet/floorlet price paying $N\max(\pm(I(T)/I_0 - (1 + K)^T), 0)$.
    pub fn zciis_option_price(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        maturity: f64,
        strike_rate: T,
        notional: T,
        is_cap: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, maturity, true, "ZCIIS maturity > 0")?;
            let k = log_compound(strike_rate, maturity)?;
            let (pn, _, und) = self.option_eval(nom, real, 0.0, maturity, k, is_cap)?;
            cfin(cfin(notional, "notional")? * pn * und, "ZCIIS option price")
        })
    }

    /// Implied annualized Bachelier normal volatility of a ZCIIS caplet/floorlet.
    pub fn zciis_option_bachelier_vol(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        maturity: f64,
        strike_rate: T,
        is_cap: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, maturity, true, "ZCIIS maturity > 0")?;
            let k = log_compound(strike_rate, maturity)?;
            let (_, gap, und) = self.option_eval(nom, real, 0.0, maturity, k, is_cap)?;
            implied_normal_vol(gap, T::zero(), T::from_f64(maturity), und, is_cap)
                .map_err(cal_err(0, "ZCIIS Bachelier vol failed"))
        })
    }

    /// Analytic JY YoY caplet/floorlet price paying $N\tau\max(\pm(I(T)/I(S) - (1 + K)), 0)$ at $T$.
    #[allow(clippy::too_many_arguments)]
    pub fn yoy_option_price(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        s: f64,
        big_t: f64,
        accrual: f64,
        strike_rate: T,
        notional: T,
        is_cap: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, accrual, true, "YoY accrual > 0")?;
            let k = log_compound(strike_rate, 1.)?;
            let (pn, _, und) = self.option_eval(nom, real, s, big_t, k, is_cap)?;
            cfin(
                cfin(notional, "notional")? * accrual * pn * und,
                "YoY option price",
            )
        })
    }

    /// Implied annualized Bachelier normal volatility of a YoY caplet/floorlet on $[S, T]$.
    pub fn yoy_option_bachelier_vol(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        s: f64,
        big_t: f64,
        strike_rate: T,
        is_cap: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let k = log_compound(strike_rate, 1.)?;
            let (_, gap, und) = self.option_eval(nom, real, s, big_t, k, is_cap)?;
            implied_normal_vol(gap, T::zero(), T::from_f64(big_t), und, is_cap)
                .map_err(cal_err(0, "YoY Bachelier vol failed"))
        })
    }

    /// Bootstraps piecewise-constant $\sigma_{I, k} \ge 0$ from ZCIIS Black76, Bachelier, or price quotes.
    pub fn calibrate_cpi_vols_from_zciis(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        quotes: &[JyZciisOptionQuote<T>],
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            let mut strips = Vec::with_capacity(quotes.len());
            for q in quotes {
                cwin(0.0, q.maturity, true, "ZCIIS maturity > 0")?;
                let kg = q
                    .strike_rate
                    .map(|sr| log_compound(sr, q.maturity))
                    .transpose()?;
                strips.push((0.0, q.maturity, kg, q.is_cap, q.quote));
            }
            self.calibrate_strips(nom, real, &strips)
        })
    }

    /// Bootstraps piecewise-constant $\sigma_{I, k} \ge 0$ from YoY Black76, Bachelier, or price quotes.
    pub fn calibrate_cpi_vols_from_yoy(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        quotes: &[JyYoyOptionQuote<T>],
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            let mut strips = Vec::with_capacity(quotes.len());
            for q in quotes {
                cwin(q.start, q.end, true, "YoY 0 <= start < end")?;
                let kg = q.strike_rate.map(|sr| log_compound(sr, 1.)).transpose()?;
                strips.push((q.start, q.end, kg, q.is_cap, q.quote));
            }
            self.calibrate_strips(nom, real, &strips)
        })
    }

    fn calibrate_strips(
        &self,
        nom: &impl YieldTermStructure<T>,
        real: &impl YieldTermStructure<T>,
        strips: &[Strip<T>],
    ) -> CamResult<Self> {
        let ok = !strips.is_empty() && !strips.windows(2).any(|w| w[1].1 <= w[0].1);
        req(
            ok,
            E::InvalidKnotTimes("JY calibration requires increasing quotes"),
        )?;
        let (nir, rir) = (&self.nominal_ir, &self.real_ir);
        // Zero-coupon Black quotes have exactly the coupled FX variance,
        // with nominal and real rates as the domestic and foreign factors.
        if strips
            .iter()
            .all(|(s, _, _, _, q)| *s == 0. && matches!(q, JyInflationOptionQuoteKind::BlackVol(_)))
        {
            let mut quotes = Vec::with_capacity(strips.len());
            for &(_, t, _, _, q) in strips {
                cpos(nom.discount_factor(0.), "nom DF")?;
                cpos(nom.discount_factor(t), "nom DF")?;
                cpos(real.discount_factor(0.), "real DF")?;
                cpos(real.discount_factor(t), "real DF")?;
                let JyInflationOptionQuoteKind::BlackVol(vol) = q else {
                    unreachable!()
                };
                quotes.push(super::FxOptionQuote::new(t, cpos(vol, "Black vol > 0")?));
            }
            let cpi_index = super::calibrate_cam_fx_vols(
                self.base_cpi(),
                nir,
                rir,
                self.rho_nom_real,
                self.rho_nom_cpi,
                self.rho_real_cpi,
                &quotes,
            )?;
            return Ok(Self {
                cpi_index,
                ..self.clone()
            });
        }
        let ir_k = merge_sorted_knots(nir.knot_times(), rir.knot_times());
        let rate = self.max_rate();
        let mut vols: Vec<T> = Vec::with_capacity(strips.len());

        for (k, &(sk, tk, kg, cap, quote)) in strips.iter().enumerate() {
            let tp = if k == 0 { 0.0 } else { strips[k - 1].1 };
            let pn_s = cpos(nom.discount_factor(sk), "nom DF")?;
            let pn_t = cpos(nom.discount_factor(tk), "nom DF")?;
            let pr_s = cpos(real.discount_factor(sk), "real DF")?;
            let pr_t = cpos(real.discount_factor(tk), "real DF")?;
            let (mut v_prior, mut c_base, mut c_slope) = (T::zero(), T::zero(), T::zero());
            for (m, &sm) in vols.iter().enumerate() {
                let (ms, me) = (if m == 0 { 0. } else { strips[m - 1].1 }, strips[m].1);
                let (va, cb) = (ms.max(sk), me.min(sk));
                if me > va {
                    v_prior += self
                        .strip_projection(va, me, tk, &ir_k, rate)
                        .total(sm, me - va);
                }
                if cb > ms {
                    let [v, base, slope] = self.prefix(ms, cb, sk, tk, &ir_k);
                    v_prior += v;
                    c_base += base + slope * sm;
                }
            }
            if sk > tp {
                let [v, base, slope] = self.prefix(tp, sk, sk, tk, &ir_k);
                v_prior += v;
                c_base += base;
                c_slope = slope;
            }
            let act_s = tp.max(sk);
            let post = self.strip_projection(act_s, tk, tk, &ir_k, rate);
            let growth = ql_curves::log_discount_ratio(nom, sk, pn_s, tk, pn_t)
                - ql_curves::log_discount_ratio(real, sk, pr_s, tk, pr_t);
            let s_k = if matches!(quote, JyInflationOptionQuoteKind::BlackVol(_))
                || (c_slope.val() == 0.0 && !c_slope.has_nonzero_derivative_lanes())
            {
                let log_fwd = growth + c_base;
                let tv = Self::quote_var(quote, log_fwd, kg.unwrap_or(log_fwd), pn_t, tk, cap, k)?;
                post.fit(tk - act_s, v_prior, tv, k, tk)?
            } else {
                let (norm, qp) = match quote {
                    JyInflationOptionQuoteKind::NormalVol(v) => (true, cpos(v, "Normal vol > 0")?),
                    JyInflationOptionQuoteKind::Price(pv) => (false, cpos(pv, "price > 0")? / pn_t),
                    JyInflationOptionQuoteKind::BlackVol(_) => unreachable!(),
                };
                let dt = tk - act_s;
                let c_t = [
                    v_prior + post.residual * dt,
                    post.spot + post.spot_low,
                    growth + c_base,
                    c_slope,
                    qp,
                ];
                let (c_f, k_f) = (c_t.map(Real::val), kg.map(Real::val));
                let res_f = |x: f64| yoy_res(x, tk, dt, c_f, k_f, cap, norm);
                let s_vtx = (-c_f[1]).max(0.);
                let (r0, rv) = (res_f(0.0), res_f(s_vtx));
                let (s_lo, r_lo) = if rv < r0 { (s_vtx, rv) } else { (0.0, r0) };
                let price_scale = qp.val() * if norm { tk.sqrt() } else { 1. };
                let tol = 64. * f64::EPSILON * price_scale;
                req(
                    r_lo <= tol,
                    E::CalendarArbitrage {
                        step: k,
                        expiry: tk,
                    },
                )?;
                if r_lo >= -tol {
                    if s_lo == 0.0 {
                        T::zero()
                    } else {
                        (-c_t[1]).max_val(T::zero())
                    }
                } else {
                    let mut hi = (s_lo + 0.05).max(s_lo * 1.5);
                    while res_f(hi) < 0.0 && hi < 20.0 {
                        hi *= 2.0;
                    }
                    let s_star = brent_solve(res_f, s_lo, hi, (tol / dt.sqrt()).min(1e-13), 200)
                        .map_err(cal_err(k, "coupled YoY solve"))?;
                    let slope = yoy_res(
                        Dual::<1>::variable(s_star, 0),
                        tk,
                        dt,
                        c_f.map(Dual::from_value),
                        k_f.map(Dual::from_value),
                        cap,
                        norm,
                    )
                    .d[0];
                    try_ift_lift_1d_iterated(s_star, slope, |s| {
                        yoy_res(s, tk, dt, c_t, kg, cap, norm)
                    })
                    .map_err(cal_err(k, "coupled YoY IFT"))?
                }
            };
            vols.push(s_k);
        }

        let knots = strips[..strips.len() - 1].iter().map(|s| s.1).collect();
        let (rnr, rni, rri) = (self.rho_nom_real, self.rho_nom_cpi, self.rho_real_cpi);
        Self::try_new(
            nir.clone(),
            rir.clone(),
            self.base_cpi(),
            knots,
            vols,
            rnr,
            rni,
            rri,
        )
    }
}

// =============================================================================
// 2. Shifted CIR++ Stochastic Credit (`CrCirppComponent<T>`)
// =============================================================================

// Inputs are validated survival probabilities. Differencing before division
// keeps adjacent quotes distinct and gives the right hazard risk at equality.
pub(crate) fn forward_hazard<T: Real>(start: T, end: T, dt: f64) -> T {
    let log_ratio = if end.val() > 0.5 * start.val() {
        ((end - start) / start).ln_1p()
    } else {
        (end / start).ln()
    };
    -log_ratio / dt
}

/// Path discretization scheme for [`CrCirppComponent::step_with_scheme`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CirppDiscretization {
    /// Positivity-preserving Andersen (2008) QE scheme with $C^2$ quintic blending across
    /// $\psi \in [1.2, 1.8]$ and smooth softplus floor on the exponential branch.
    #[default]
    AndersenQe,
    /// Brigo–Alfonsi square-root scheme with smooth positivity floor.
    BrigoAlfonsi,
}

/// Single-name CDS contract terms over `[start_time, payment_times.last()]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdsContract<'a, T: Real = f64> {
    pub start_time: f64,
    pub payment_times: &'a [f64],
    pub accruals: &'a [f64],
    pub spread: T,
    pub recovery_rate: T,
    pub notional: T,
}

/// Single-name CDS valuation summary under [`CrCirppComponent`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdsValuation<T: Real = f64> {
    pub protection_leg_pv: T,
    pub risky_pv01: T,
    pub fair_spread: T,
    pub npv: T,
}

/// Brigo–Mercurio / ORE shifted CIR++ stochastic credit model:
/// $\lambda(t) = y(t) + \psi(t)$, $dy = \kappa(\theta - y)\,dt + \sigma\sqrt{y}\,dW_t$, $y(0) = y_0 > 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct CrCirppComponent<T: Real = f64> {
    kappa: T,
    theta: T,
    sigma: T,
    y0: T,
    pillar_times: Vec<f64>,
    survival_probs: Vec<T>,
    cum_hazards: Vec<T>,
    hazard_rates: Vec<T>,
}

impl<T: Real> CrCirppComponent<T> {
    /// Validated shifted CIR++ constructor fitting market survival pillars `(pillar_times, survival_probs)`.
    pub fn try_new(
        kappa: T,
        theta: T,
        sigma: T,
        y0: T,
        pillar_times: Vec<f64>,
        survival_probs: Vec<T>,
    ) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            cpos(kappa, "CIR++ kappa > 0")?;
            cpos(theta, "CIR++ theta > 0")?;
            req(
                cfin(sigma, "CIR++ sigma")?.val() >= 0.0,
                E::NegativeVolatility("CIR++ sigma >= 0"),
            )?;
            cpos(y0, "CIR++ y0 > 0")?;
            let (pt_ok, q_ok) = (
                !pillar_times.is_empty() && pillar_times.len() == survival_probs.len(),
                !survival_probs
                    .iter()
                    .any(|q| !q.all_lanes_finite() || q.val() <= 0.0 || q.val() > 1.0)
                    && !survival_probs.windows(2).any(|w| w[1].val() > w[0].val()),
            );
            req(pt_ok, E::ParameterLengthMismatch("CIR++ schedule invalid"))?;
            let t_ok = !pillar_times.iter().any(|t| !t.is_finite() || *t < 0.0)
                && !pillar_times.windows(2).any(|w| w[1] <= w[0]);
            req(
                t_ok,
                E::InvalidKnotTimes("CIR++ pillar times increasing >= 0"),
            )?;
            req(
                q_ok,
                E::NonFiniteInput("CIR++ Q_mkt in (0, 1] non-increasing"),
            )?;
            let (pt, sp) = if pillar_times[0] == 0.0 {
                let ok0 = survival_probs[0].val() == 1.0 && pillar_times.len() >= 2;
                req(
                    ok0,
                    E::InvalidKnotTimes("CIR++ Q(0)=1 and >= 1 positive pillar"),
                )?;
                (pillar_times[1..].to_vec(), survival_probs[1..].to_vec())
            } else {
                (pillar_times, survival_probs)
            };

            let (mut ch, mut hr) = (Vec::with_capacity(pt.len()), Vec::with_capacity(pt.len()));
            let (mut prev_t, mut prev_q) = (0., T::one());
            for (&ti, &qi) in pt.iter().zip(&sp) {
                let rate = forward_hazard(prev_q, qi, ti - prev_t);
                hr.push(cfin(rate, "CIR++ forward hazard rate")?);
                ch.push(cfin(-qi.ln(), "CIR++ cumulative hazard")?);
                (prev_t, prev_q) = (ti, qi);
            }
            Ok(Self {
                kappa,
                theta,
                sigma,
                y0,
                pillar_times: pt,
                survival_probs: sp,
                cum_hazards: ch,
                hazard_rates: hr,
            })
        })
    }

    pub fn kappa(&self) -> T {
        self.kappa
    }
    pub fn theta(&self) -> T {
        self.theta
    }
    pub fn sigma(&self) -> T {
        self.sigma
    }
    pub fn y0(&self) -> T {
        self.y0
    }
    pub fn pillar_times(&self) -> &[f64] {
        &self.pillar_times
    }
    pub fn market_survival_pillars(&self) -> &[T] {
        &self.survival_probs
    }

    /// Returns `true` iff the Feller condition $2\kappa\theta \ge \sigma^2$ holds.
    pub fn feller_satisfied(&self) -> bool {
        2.0 * self.kappa.val() * self.theta.val() >= self.sigma.val() * self.sigma.val()
    }

    /// Exact affine CIR coefficients $(\ln A_{\mathrm{CIR}}(t, T),\, B_{\mathrm{CIR}}(t, T))$
    /// with smooth Taylor branches as $\sigma \to 0$ or $\gamma(T - t) \to 0$.
    pub fn cir_log_a_and_b(&self, t: f64, big_t: f64) -> CamResult<(T, T)> {
        TapeScope::rollback_on_err(|| {
            cwin(t, big_t, false, "CIR affine requires 0 <= t <= T")?;
            let r = cir_riccati(self.kappa, self.sigma, T::from_f64(big_t - t))
                .map_err(|_| E::NonFiniteInput("CIR Riccati out of range"))?;
            Ok((
                cfin(-self.kappa * self.theta * r.integral, "CIR log A")?,
                r.b,
            ))
        })
    }

    /// Exact affine CIR bond coefficients $(A_{\mathrm{CIR}}(t, T),\, B_{\mathrm{CIR}}(t, T))$.
    pub fn cir_affine_coefficients(&self, t: f64, big_t: f64) -> CamResult<(T, T)> {
        TapeScope::rollback_on_err(|| self.cir_log_a_and_b(t, big_t).map(|(la, b)| (la.exp(), b)))
    }

    /// Exact affine CIR bond $P_{\mathrm{CIR}}(t, T; y_t) = A_{\mathrm{CIR}}(t, T)\exp(-B_{\mathrm{CIR}}(t, T) y_t)$.
    pub fn cir_bond(&self, t: f64, big_t: f64, y_t: T) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let y = cfin(y_t, "CIR y_t")?;
            let (la, b) = self.cir_log_a_and_b(t, big_t)?;
            cfin((la - b * y).exp(), "CIR bond")
        })
    }

    /// Piecewise log-linear market cumulative hazard $H_{\mathrm{mkt}}(T) = -\ln Q_{\mathrm{mkt}}(0, T)$.
    pub fn market_cumulative_hazard(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, t, false, "market hazard time >= 0")?;
            if t == 0.0 {
                return Ok(T::zero());
            }
            let idx = self.pillar_times.partition_point(|&pt| pt < t);
            if self.pillar_times.get(idx) == Some(&t) {
                return Ok(self.cum_hazards[idx]);
            }
            let (start, h) = if idx == 0 {
                (0., T::zero())
            } else {
                (self.pillar_times[idx - 1], self.cum_hazards[idx - 1])
            };
            let r = self.hazard_rates[idx.min(self.hazard_rates.len() - 1)];
            cfin(h + r * (t - start), "CIR++ cumulative hazard")
        })
    }

    /// Interpolated market survival probability $Q_{\mathrm{mkt}}(0, T)$.
    pub fn market_survival_probability(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let idx = self.pillar_times.partition_point(|&pt| pt < t);
            if self.pillar_times.get(idx) == Some(&t) {
                return Ok(self.survival_probs[idx]);
            }
            cfin(
                (-self.market_cumulative_hazard(t)?).exp(),
                "CIR++ market survival",
            )
        })
    }

    /// Piecewise-constant market instantaneous forward hazard rate $h_{\mathrm{mkt}}(t)$.
    pub fn market_hazard_rate(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, t, false, "hazard rate time >= 0")?;
            let idx = self.pillar_times.partition_point(|&pt| pt <= t);
            Ok(self.hazard_rates[idx.min(self.hazard_rates.len() - 1)])
        })
    }

    // With B = B(t1-t0), the conditional negative log survival is
    // dH_market + B (y_t0 - reference). Compose the Riccati flow at t0
    // instead of differencing nearly equal bond prices on short windows.
    fn shift_terms(&self, t0: f64, t1: f64, b: T) -> CamResult<(T, T)> {
        if t0 == 0. {
            return Ok((self.market_cumulative_hazard(t1)?, self.y0));
        }
        let mut start = t0;
        let mut i = self.pillar_times.partition_point(|&pt| pt <= t0);
        let mut market = T::zero();
        while start < t1 {
            let end = self.pillar_times.get(i).copied().unwrap_or(t1).min(t1);
            market += self.hazard_rates[i.min(self.hazard_rates.len() - 1)] * (end - start);
            start = end;
            i += 1;
        }
        Ok((market, self.forward_state(t0, b, self.y0)?))
    }

    // Compose the CIR Riccati flow to the start of a coupon. Its reference
    // state times B(end-start) gives the forward log bond adjustment.
    fn forward_state(&self, age: f64, b: T, y: T) -> CamResult<T> {
        if age == 0. {
            return Ok(y);
        }
        let r = cir_riccati(self.kappa, self.sigma, T::from_f64(age))
            .map_err(|_| E::NonFiniteInput("CIR Riccati out of range"))?;
        let base = CirShortRateParams::new(y, self.kappa, self.theta, self.sigma);
        cfin(base.forward_state(b, r.b, r.b_prime), "CIR forward state")
    }

    fn forward_hazard_increment(&self, t: f64, s: f64, end: f64, y: T) -> CamResult<T> {
        let (_, b) = self.cir_log_a_and_b(s, end)?;
        let (market, reference) = self.shift_terms(s, end, b)?;
        let state = self.forward_state(s - t, b, y)?;
        cfin(market + b * (state - reference), "CIR++ forward hazard")
    }

    fn conditional_hazard(&self, t0: f64, t1: f64, y: T) -> CamResult<T> {
        self.forward_hazard_increment(t0, t0, t1, y)
    }

    /// Integrated deterministic shift $\Psi(t_0, t_1) = \int_{t_0}^{t_1}\psi(u)\,du$ fitting
    /// $S(0, T \mid y_0) = Q_{\mathrm{mkt}}(0, T)$ identically at $t = 0$.
    pub fn integrated_shift(&self, t0: f64, t1: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, t1, false, "CIR++ shift requires 0 <= t0 <= t1")?;
            if t0 == t1 {
                return Ok(T::zero());
            }
            let (la, b) = self.cir_log_a_and_b(t0, t1)?;
            let (market, reference) = self.shift_terms(t0, t1, b)?;
            cfin(market + la - b * reference, "CIR++ integrated shift")
        })
    }

    /// Instantaneous deterministic shift $\psi(t) = h_{\mathrm{mkt}}(t) - \kappa\theta B(t) - B'(t) y_0$.
    pub fn instantaneous_shift(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, t, false, "CIR++ shift time >= 0")?;
            let r = cir_riccati(self.kappa, self.sigma, T::from_f64(t))
                .map_err(|_| E::NonFiniteInput("CIR Riccati out of range"))?;
            cfin(
                self.market_hazard_rate(t)? - self.kappa * self.theta * r.b - r.b_prime * self.y0,
                "CIR++ shift",
            )
        })
    }

    /// Conditional survival probability $S(t, T \mid y_t) = \exp(-\Psi(t, T)) P_{\mathrm{CIR}}(t, T; y_t)$.
    pub fn survival_probability(&self, t: f64, big_t: f64, y_t: T) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t, big_t, false, "CIR++ survival requires 0 <= t <= T")?;
            let y = cfin(y_t, "CIR++ y_t")?;
            if big_t == t {
                return Ok(T::one());
            }
            cfin(
                (-self.conditional_hazard(t, big_t, y)?).exp(),
                "CIR++ survival probability",
            )
        })
    }

    /// Positivity-preserving path step `(y_next, integrated_lambda_step)` using Andersen QE.
    pub fn step(&self, t0: f64, t1: f64, y_t0: T, z: T) -> CamResult<(T, T)> {
        self.step_with_scheme(t0, t1, y_t0, z, CirppDiscretization::AndersenQe)
    }

    /// Positive CIR state and integrated shifted intensity on $[t_0, t_1]$.
    /// QE matches the one-step conditional survival. Multi-step survival
    /// still has time-discretization error. A negative market shift can imply
    /// conditional survival above one, requiring a signed intensity integral.
    pub fn step_with_scheme(
        &self,
        t0: f64,
        t1: f64,
        y_t0: T,
        z: T,
        scheme: CirppDiscretization,
    ) -> CamResult<(T, T)> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, t1, false, "CIR++ step requires 0 <= t0 <= t1")?;
            cnneg(y_t0, "CIR++ y_t0 >= 0")?;
            cfin(z, "CIR++ normal draw")?;
            let dt = t1 - t0;
            if dt == 0. {
                return Ok((y_t0, T::zero()));
            }
            let (y_next, integrated) = match scheme {
                CirppDiscretization::AndersenQe => {
                    let h = self.conditional_hazard(t0, t1, y_t0)?;
                    let (mean, vf, _) = HestonQeMoments::new(self.kappa, T::from_f64(dt))
                        .evaluate(y_t0, self.theta);
                    if mean.val() <= 0. || vf.val() <= 0. {
                        (mean, h)
                    } else {
                        // Start with the trapezoid's endpoint loading. For h>=0,
                        // Jensen gives log E[exp(-a Y)] >= -a E[Y] >= -h
                        // under this cap, keeping the corrected integral positive.
                        let half_dt = 0.5 * dt;
                        let a = if h.val() <= 0. {
                            T::zero()
                        } else if h.val() >= 1.1 * (half_dt * mean.val()) {
                            T::from_f64(half_dt)
                        } else {
                            let ratio = h / (mean * half_dt);
                            smooth_quintic(ratio, 0., 0.1)
                                * smooth_upper_bound(ratio, T::one(), 0.1)
                                * half_dt
                        };
                        let (next, log_factor) =
                            smooth_cir_qe(mean, self.sigma, vf.sqrt(), z, -self.sigma * a);
                        (next, h - log_factor)
                    }
                }
                CirppDiscretization::BrigoAlfonsi => {
                    let c = T::one() - self.kappa * (0.5 * dt);
                    req(
                        c.val() > 0.05,
                        E::InvalidTimeWindow("Brigo-Alfonsi kappa*dt < 1.9"),
                    )?;
                    let v = c * (y_t0 + T::from_f64(1e-18)).sqrt()
                        + (self.sigma * dt.sqrt() * z) / (c * 2.0);
                    let y_raw =
                        v * v + (self.kappa * self.theta - self.sigma * self.sigma * 0.25) * dt;
                    let next = smooth_softplus(
                        y_raw - 1e-10,
                        (1e-4 * self.theta.val().max(1e-4)).max(1e-8),
                    ) + 1e-10;
                    (
                        next,
                        (y_t0 + next) * (0.5 * dt) + self.integrated_shift(t0, t1)?,
                    )
                }
            };
            Ok((
                cnneg(y_next, "CIR++ next state")?,
                cfin(integrated, "CIR++ integrated intensity")?,
            ))
        })
    }

    fn fep_pv(
        &self,
        dc: &impl YieldTermStructure<T>,
        cds: &CdsContract<'_, T>,
        payer: bool,
        ko: bool,
    ) -> CamResult<T> {
        if !payer || ko {
            return Ok(T::zero());
        }
        let h = self.market_cumulative_hazard(cds.start_time)?;
        let df = cpos(dc.discount_factor(cds.start_time), "CDS expiry discount")?;
        cfin(
            cds.notional * (T::one() - cds.recovery_rate) * df * (-(-h).exp_m1()),
            "front end protection",
        )
    }

    /// Evaluates a single-name CDS at `val_time <= cds.start_time` given state `y_t`.
    pub fn cds_valuation(
        &self,
        dc: &impl YieldTermStructure<T>,
        cds: &CdsContract<'_, T>,
        val_time: f64,
        y_t: T,
        buy_protection: bool,
    ) -> CamResult<CdsValuation<T>> {
        TapeScope::rollback_on_err(|| {
            cwin(
                val_time,
                cds.start_time,
                false,
                "CDS requires 0 <= val_time <= start_time",
            )?;
            let (pt, ac) = (cds.payment_times, cds.accruals);
            let ok_len = !pt.is_empty() && pt.len() == ac.len();
            req(ok_len, E::ParameterLengthMismatch("CDS schedule invalid"))?;
            let bad = pt[0] <= cds.start_time
                || pt.iter().any(|t| !t.is_finite())
                || pt.windows(2).any(|w| w[1] <= w[0])
                || ac.iter().any(|&a| !a.is_finite() || a <= 0.0);
            req(
                !bad,
                E::InvalidKnotTimes("CDS payment_times/accruals invalid"),
            )?;
            cfin(cds.spread, "CDS spread")?;
            req(
                cnneg(cds.recovery_rate, "CDS recovery")?.val() < 1.0,
                E::NonFiniteInput("recovery < 1"),
            )?;
            cpos(cds.notional, "CDS notional > 0")?;
            cfin(y_t, "CDS y_t")?;

            let df = |t| cpos(dc.discount_factor(t), "CDS DF");
            let (df_v, lgd) = (df(val_time)?, T::one() - cds.recovery_rate);
            let mut t_p = cds.start_time;
            let mut s_p = self.survival_probability(val_time, cds.start_time, y_t)?;
            let (mut prot, mut rpv01) = (T::zero(), T::zero());
            for (&ti, &tau) in pt.iter().zip(ac) {
                let (df_i, df_m) = (df(ti)? / df_v, df(0.5 * (t_p + ti))? / df_v);
                let s_i = self.survival_probability(val_time, ti, y_t)?;
                let dp = if (s_p.val() - s_i.val()).abs() < 1e-5 * s_p.val() {
                    let h = self.forward_hazard_increment(val_time, t_p, ti, y_t)?;
                    -s_p * (-h).exp_m1()
                } else {
                    s_p - s_i
                };
                prot += lgd * df_m * dp;
                rpv01 += (df_i * s_i + df_m * dp * 0.5) * tau;
                (t_p, s_p) = (ti, s_i);
            }
            cpos(rpv01, "CDS RPV01 > 0")?;
            let buyer = cds.notional * (prot - cds.spread * rpv01);
            Ok(CdsValuation {
                protection_leg_pv: cfin(cds.notional * prot, "CDS protection PV")?,
                risky_pv01: rpv01,
                fair_spread: cfin(prot / rpv01, "CDS fair spread")?,
                npv: cfin(if buy_protection { buyer } else { -buyer }, "CDS NPV")?,
            })
        })
    }

    /// Fair par CDS spread at `val_time <= cds.start_time`.
    pub fn cds_fair_spread(
        &self,
        dc: &impl YieldTermStructure<T>,
        cds: &CdsContract<'_, T>,
        val_time: f64,
        y_t: T,
    ) -> CamResult<T> {
        Ok(self
            .cds_valuation(dc, cds, val_time, y_t, true)?
            .fair_spread)
    }

    /// Exact Brigo–Mercurio / Jamshidian European single-name CDS option price at $t = 0$
    /// expiring at `cds.start_time` with strike spread `cds.spread`.
    pub fn cds_option_price(
        &self,
        dc: &impl YieldTermStructure<T>,
        cds: &CdsContract<'_, T>,
        is_payer: bool,
        knocks_out: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            let exp = cds.start_time;
            cwin(0.0, exp, false, "CDS option expiry >= 0")?;
            cnneg(cds.spread, "CDS option strike >= 0")?;
            let fwd = self.cds_valuation(dc, cds, 0.0, self.y0, true)?;
            let fep = self.fep_pv(dc, cds, is_payer, knocks_out)?;
            if exp == 0. || crate::cos::passive_zero(self.sigma) {
                return cfin(
                    (if is_payer { fwd.npv } else { -fwd.npv }).max_val(T::zero()) + fep,
                    "CDS option price",
                );
            }

            let df_e = dc.discount_factor(exp);
            let q_e = self.market_survival_probability(exp)?;
            let (lgd, n) = (T::one() - cds.recovery_rate, cds.payment_times.len());
            let mut cd = Vec::with_capacity(n);
            let mut tp = exp;
            for (&ti, &tau) in cds.payment_times.iter().zip(cds.accruals) {
                let c =
                    (lgd - cds.spread * (0.5 * tau)) * (dc.discount_factor(0.5 * (tp + ti)) / df_e);
                let d = cds.spread * tau * (dc.discount_factor(ti) / df_e);
                cd.push((c, d));
                tp = ti;
            }
            let c1 = cd[0].0;
            let mut terms = Vec::with_capacity(n);
            for i in 0..n {
                let g = cd[i].0 + cd[i].1 - if i + 1 < n { cd[i + 1].0 } else { T::zero() };
                req(
                    g.val() >= -1e-14,
                    E::NonFiniteInput("CDS Jamshidian weights >= 0"),
                )?;
                let ti = cds.payment_times[i];
                let (_, b) = self.cir_log_a_and_b(exp, ti)?;
                let (market, reference) = self.shift_terms(exp, ti, b)?;
                let log_a = cfin(
                    b * reference - market,
                    "CDS log affine survival coefficient",
                )?;
                terms.push(CirOptionFlow {
                    amount: g,
                    discount: self.market_survival_probability(ti)?,
                    log_a,
                    b,
                    change: None,
                });
            }
            if c1.val() <= 0.0 {
                return Ok(if is_payer {
                    fep
                } else {
                    (-fwd.npv).max_val(T::zero()) + fep
                });
            }
            // Receiving protection premium is a call on the survival bond.
            let base = CirShortRateParams::new(self.y0, self.kappa, self.theta, self.sigma);
            let value = jamshidian_cir_bond_option(&base, &terms, q_e, exp, c1, !is_payer)?;
            cfin(cds.notional * df_e * value + fep, "CDS option price")
        })
    }

    /// Black76 single-name CDS option price for spread volatility `black_vol`.
    pub fn cds_option_price_black(
        &self,
        dc: &impl YieldTermStructure<T>,
        cds: &CdsContract<'_, T>,
        black_vol: T,
        is_payer: bool,
        knocks_out: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, cds.start_time, true, "Black CDS expiry > 0")?;
            req(
                cfin(black_vol, "CDS Black vol")?.val() >= 0.0,
                E::NegativeVolatility("CDS vol >= 0"),
            )?;
            let fwd = self.cds_valuation(dc, cds, 0.0, self.y0, true)?;
            let t = T::from_f64(cds.start_time);
            let b = black76_undiscounted(fwd.fair_spread, cds.spread, black_vol, t, is_payer);
            cfin(
                cds.notional * fwd.risky_pv01 * b + self.fep_pv(dc, cds, is_payer, knocks_out)?,
                "Black CDS option price",
            )
        })
    }

    /// Implied Black76 spread volatility matching the exact CIR++ knocked-out CDS option price.
    pub fn cds_option_implied_vol(
        &self,
        dc: &impl YieldTermStructure<T>,
        cds: &CdsContract<'_, T>,
        is_payer: bool,
    ) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, cds.start_time, true, "CDS implied vol expiry > 0")?;
            cpos(cds.spread, "CDS strike > 0")?;
            let unit = CdsContract {
                notional: T::one(),
                ..*cds
            };
            let fwd = self.cds_valuation(dc, &unit, 0.0, self.y0, true)?;
            let ko = self.cds_option_price(dc, &unit, is_payer, true)?;
            let t = T::from_f64(cds.start_time);
            implied_black_vol(
                fwd.fair_spread,
                cds.spread,
                t,
                ko / fwd.risky_pv01,
                is_payer,
            )
            .map_err(cal_err(0, "CDS Black vol inversion failed"))
        })
    }
}

// =============================================================================
// 3. Cross-Asset Model Projection (`ProjectedCrossAssetModel<T>`)
// =============================================================================

/// Subset selection specification for [`ProjectedCrossAssetModel`].
///
/// Domestic currency `0` is always retained as numeraire. Retaining any foreign currency `c >= 1`,
/// FX index `c - 1`, or component denominated in currency `c` retains currency `c` and FX `c - 1`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CrossAssetProjectionSpec {
    pub currencies: Vec<usize>,
    pub fx: Vec<usize>,
    pub inf: Vec<usize>,
    pub cr: Vec<usize>,
    pub eq: Vec<usize>,
    pub com: Vec<usize>,
}

/// Borrowed curve-provider view projecting full-model IR curves onto retained currencies.
pub struct ProjectedCrossAssetCurves<'a, T: Real, P: CrossAssetCurveProvider<T> + ?Sized> {
    full_curves: &'a P,
    currency_map: &'a [usize],
    _marker: std::marker::PhantomData<T>,
}

impl<T: Real, P: CrossAssetCurveProvider<T> + ?Sized> CrossAssetCurveProvider<T>
    for ProjectedCrossAssetCurves<'_, T, P>
{
    fn num_ir_curves(&self) -> usize {
        self.currency_map.len()
    }
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self.full_curves
            .ir_discount_factor(self.currency_map[ccy_idx], t)
    }
    fn ir_log_discount_ratio(&self, ccy: usize, start: f64, ds: T, end: f64, dt: T) -> T {
        self.full_curves
            .ir_log_discount_ratio(self.currency_map[ccy], start, ds, end, dt)
    }
}

/// Lower-dimensional projection of a full [`CrossAssetModel`] onto a selected subset of
/// currencies, FX, inflation, credit, equity, and commodity components with active Brownian
/// indices, projected PSD correlation matrix, and state-embedding index map.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedCrossAssetModel<T: Real = f64> {
    pub model: CrossAssetModel<T>,
    pub full_num_currencies: usize,
    pub full_state_dim: usize,
    pub currency_indices: Vec<usize>,
    pub fx_indices: Vec<usize>,
    pub inf_indices: Vec<usize>,
    pub cr_indices: Vec<usize>,
    pub eq_indices: Vec<usize>,
    pub com_indices: Vec<usize>,
    pub brownian_indices: Vec<usize>,
    pub state_embedding_map: Vec<usize>,
}

fn sorted_dedup(src: &[usize], count: usize) -> CamResult<Vec<usize>> {
    if let Some(&index) = src.iter().find(|&&i| i >= count) {
        return Err(E::InvalidComponentIndex { index, count });
    }
    let mut v = src.to_vec();
    v.sort_unstable();
    v.dedup();
    Ok(v)
}

impl<T: Real> ProjectedCrossAssetModel<T> {
    /// Projects `full` onto the component subset specified by `spec`.
    pub fn try_new(full: &CrossAssetModel<T>, spec: &CrossAssetProjectionSpec) -> CamResult<Self> {
        TapeScope::rollback_on_err(|| {
            full.validate()?;
            let n_ccy = full.num_currencies();
            if let Some(&index) = spec.currencies.iter().find(|&&c| c >= n_ccy) {
                return Err(E::InvalidCurrencyIndex {
                    index,
                    count: n_ccy,
                });
            }
            let _ = sorted_dedup(&spec.fx, full.fx.len())?;
            let (inf_i, cr_i) = (
                sorted_dedup(&spec.inf, full.inf.len())?,
                sorted_dedup(&spec.cr, full.cr.len())?,
            );
            let (eq_i, com_i) = (
                sorted_dedup(&spec.eq, full.eq.len())?,
                sorted_dedup(&spec.com, full.com.len())?,
            );

            let mut ccy_i = vec![0];
            ccy_i.extend_from_slice(&spec.currencies);
            ccy_i.extend(spec.fx.iter().map(|&j| j + 1));
            ccy_i.extend(inf_i.iter().map(|&i| full.inf[i].currency_idx()));
            ccy_i.extend(cr_i.iter().map(|&i| full.cr[i].currency_idx()));
            ccy_i.extend(eq_i.iter().map(|&k| full.eq[k].currency_idx()));
            ccy_i.extend(com_i.iter().map(|&k| full.com[k].currency_idx()));
            ccy_i.sort_unstable();
            ccy_i.dedup();

            let mut remap = vec![usize::MAX; n_ccy];
            for (nc, &oc) in ccy_i.iter().enumerate() {
                remap[oc] = nc;
            }
            let fx_i: Vec<usize> = ccy_i.iter().filter(|&&c| c > 0).map(|&c| c - 1).collect();

            let ir = ccy_i.iter().map(|&c| full.ir[c].clone()).collect();
            let fx = fx_i.iter().map(|&j| full.fx[j].clone()).collect();
            let (mut inf, mut cr, mut eq, mut com) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let (mut br, mut sm) = (Vec::new(), Vec::new());
            let mut push_map = |f: usize, states: &[usize]| {
                br.push(f);
                sm.extend_from_slice(states);
            };
            for &c in &ccy_i {
                push_map(full.ir_factor_idx(c), &[full.ir_state_idx(c)]);
            }
            for &j in &fx_i {
                push_map(full.fx_factor_idx(j), &[full.fx_state_idx(j)]);
            }
            for &i in &inf_i {
                let c = &full.inf[i];
                let (nc, (z, y)) = (remap[c.currency_idx()], full.inf_state_indices(i));
                inf.push(InfDkComponent::new(nc, c.base_cpi(), c.lgm().clone())?);
                push_map(full.inf_factor_idx(i), &[z, y]);
            }
            for &i in &cr_i {
                let c = &full.cr[i];
                let (nc, (z, y)) = (remap[c.currency_idx()], full.cr_state_indices(i));
                cr.push(CrLgm1fComponent::new(nc, c.lgm().clone())?);
                push_map(full.cr_factor_idx(i), &[z, y]);
            }
            for &k in &eq_i {
                let c = &full.eq[k];
                let (nc, kt, vl) = (
                    remap[c.currency_idx()],
                    c.knot_times().to_vec(),
                    c.vols().to_vec(),
                );
                let dc = c.dividend_curve().clone();
                eq.push(EqBsComponent::piecewise(nc, c.spot0(), dc, kt, vl)?);
                push_map(full.eq_factor_idx(k), &[full.eq_state_idx(k)]);
            }
            for &k in &com_i {
                let c = &full.com[k];
                let (nc, kt, vl) = (
                    remap[c.currency_idx()],
                    c.knot_times().to_vec(),
                    c.vols().to_vec(),
                );
                com.push(ComSchwartzComponent::piecewise(nc, c.kappa(), kt, vl)?);
                push_map(full.com_factor_idx(k), &[full.com_state_idx(k)]);
            }

            let corr = br
                .iter()
                .map(|&bi| br.iter().map(|&bj| full.corr[bi][bj]).collect())
                .collect();
            let model = CrossAssetModel::try_new(ir, fx, inf, cr, eq, com, corr)?;
            Ok(Self {
                model,
                full_num_currencies: n_ccy,
                full_state_dim: full.state_dim(),
                currency_indices: ccy_i,
                fx_indices: fx_i,
                inf_indices: inf_i,
                cr_indices: cr_i,
                eq_indices: eq_i,
                com_indices: com_i,
                brownian_indices: br,
                state_embedding_map: sm,
            })
        })
    }

    /// Convenience projection constructor specifying `(currencies, fx, inf, cr, eq)` (domestic `0` kept).
    pub fn project(
        full: &CrossAssetModel<T>,
        currencies: &[usize],
        fx: &[usize],
        inf: &[usize],
        cr: &[usize],
        eq: &[usize],
    ) -> CamResult<Self> {
        let spec = CrossAssetProjectionSpec {
            currencies: currencies.to_vec(),
            fx: fx.to_vec(),
            inf: inf.to_vec(),
            cr: cr.to_vec(),
            eq: eq.to_vec(),
            com: Vec::new(),
        };
        Self::try_new(full, &spec)
    }

    pub fn projected_correlation(&self) -> &[Vec<T>] {
        &self.model.corr
    }

    /// Borrowed projected curve-provider view selecting retained currencies from `full_curves`.
    pub fn project_curves<'a, P: CrossAssetCurveProvider<T> + ?Sized>(
        &'a self,
        full_curves: &'a P,
    ) -> CamResult<ProjectedCrossAssetCurves<'a, T, P>> {
        TapeScope::rollback_on_err(|| {
            let ok = full_curves.num_ir_curves() == self.full_num_currencies
                && self.currency_indices.len() == self.model.num_currencies()
                && self
                    .currency_indices
                    .iter()
                    .all(|&i| i < self.full_num_currencies);
            req(ok, E::ComponentCountMismatch("full_curves mismatch"))?;
            Ok(ProjectedCrossAssetCurves {
                full_curves,
                currency_map: &self.currency_indices,
                _marker: std::marker::PhantomData,
            })
        })
    }

    /// Builds a projected [`CrossAssetStepPropagator`] directly from full curves and `grid`.
    pub fn step_propagator<P: CrossAssetCurveProvider<T> + ?Sized>(
        &self,
        full_curves: &P,
        grid: &[f64],
    ) -> CamResult<CrossAssetStepPropagator<T>> {
        TapeScope::rollback_on_err(|| {
            CrossAssetStepPropagator::new(&self.model, &self.project_curves(full_curves)?, grid)
        })
    }

    /// Projects a full-model state vector onto the projected state ordering via `state_embedding_map`.
    pub fn project_state(&self, full_state: &[T]) -> CamResult<Vec<T>> {
        TapeScope::rollback_on_err(|| {
            let ok = full_state.len() == self.full_state_dim;
            req(ok, E::ParameterLengthMismatch("full_state length mismatch"))?;
            let map = &self.state_embedding_map;
            req(
                map.len() == self.model.state_dim(),
                E::ParameterLengthMismatch("state projection size"),
            )?;
            map.iter()
                .map(|&index| {
                    let z = *full_state.get(index).ok_or(E::InvalidComponentIndex {
                        index,
                        count: full_state.len(),
                    })?;
                    cfin(z, "projected state")
                })
                .collect()
        })
    }

    /// Extracts marginal `(mean, covariance)` matching the projected model from full-model moments.
    pub fn project_mean_and_covariance(
        &self,
        full_mean: &[T],
        full_cov: &[T],
    ) -> CamResult<(Vec<T>, Vec<T>)> {
        TapeScope::rollback_on_err(|| {
            let d = self.full_state_dim;
            req(
                d.checked_mul(d) == Some(full_cov.len()),
                E::ParameterLengthMismatch("full moment dimensions mismatch"),
            )?;
            let mean = self.project_state(full_mean)?;
            let mut cov = Vec::with_capacity(mean.len() * mean.len());
            for &i in &self.state_embedding_map {
                for &j in &self.state_embedding_map {
                    cov.push(cfin(full_cov[i * d + j], "projected covariance")?);
                }
            }
            Ok((mean, cov))
        })
    }
}
