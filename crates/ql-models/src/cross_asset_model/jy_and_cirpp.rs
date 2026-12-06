//! Jarrow–Yildirim 2-factor inflation (`InfJyComponent`), Brigo–Mercurio / ORE shifted CIR++
//! stochastic credit (`CrCirppComponent`), and cross-asset projection (`ProjectedCrossAssetModel`).

use super::lgm1f::merge_sorted_knots;
use super::{
    ComSchwartzComponent, CrLgm1fComponent, CrossAssetCurveProvider, CrossAssetError as E,
    CrossAssetModel, CrossAssetStepPropagator, EqBsComponent, FxBsComponent, InfDkComponent,
    IrLgm1fParametrization, integrate_piecewise_1d, pivoted_cholesky_psd,
    validate_correlation_matrix,
};
use crate::cev_gjr_clv::nc_chi2_cdf;
use ql_ad::{Dual2, Real, TapeScope, try_ift_lift_1d};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature::gauss_legendre;
use ql_math::{brent_solve, brent_solve_ad_analytic, cir_riccati};
use ql_vol::{bachelier_price, black76_undiscounted, implied_black_vol, implied_normal_vol};

type CamResult<R> = Result<R, E>;

fn req(ok: bool, err: E) -> CamResult<()> {
    if ok { Ok(()) } else { Err(err) }
}
fn cpos<T: Real>(x: T, m: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite() && x.val() > 0.0, E::NonFiniteInput(m)).map(|()| x)
}
fn cfin<T: Real>(x: T, m: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite(), E::NonFiniteInput(m)).map(|()| x)
}
fn cnneg<T: Real>(x: T, m: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite() && x.val() >= 0.0, E::NonFiniteInput(m)).map(|()| x)
}
fn cwin(t0: f64, t1: f64, strict: bool, m: &'static str) -> CamResult<()> {
    let ok =
        t0.is_finite() && t1.is_finite() && t0 >= 0.0 && if strict { t1 > t0 } else { t1 >= t0 };
    req(ok, E::InvalidTimeWindow(m))
}
fn cal_err<Err>(step: usize, reason: &'static str) -> impl FnOnce(Err) -> E {
    move |_| E::CalibrationFailed { step, reason }
}

fn integrate_arr<T: Real, const N: usize>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(f64) -> [T; N],
) -> [T; N] {
    let mut tot = [T::zero(); N];
    if t1 <= t0 {
        return tot;
    }
    let (rule, rate) = (gauss_legendre(16), rate_scale.max(1.0));
    let mut bnd = vec![t0];
    bnd.extend(
        knots
            .iter()
            .copied()
            .filter(|&k| k > t0 + 1e-13 && k < t1 - 1e-13),
    );
    bnd.push(t1);
    for w in bnd.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b - a <= 1e-13 {
            continue;
        }
        let n = (((b - a) * rate).ceil() as usize).clamp(1, 64);
        let h = (b - a) / (n as f64);
        for s in 0..n {
            let sa = a + (s as f64) * h;
            let sb = if s + 1 == n { b } else { sa + h };
            let (mid, half, mut sub) = (0.5 * (sa + sb), 0.5 * (sb - sa), [T::zero(); N]);
            for (&qx, &qw) in rule.nodes().iter().zip(rule.weights()) {
                let v = f(mid + half * qx);
                for i in 0..N {
                    sub[i] += v[i] * qw;
                }
            }
            for i in 0..N {
                tot[i] += sub[i] * half;
            }
        }
    }
    tot
}

fn solve_strip_quad<T: Real>(
    dt: f64,
    b: T,
    d: T,
    scale: f64,
    step: usize,
    expiry: f64,
) -> CamResult<T> {
    let (disc, tol, arb) = (
        b * b - d * dt,
        1e-14 * scale.max(1.0),
        E::CalendarArbitrage { step, expiry },
    );
    req(disc.val() >= -tol, arb.clone())?;
    let sd = if disc.val() <= 0.0 {
        T::zero()
    } else {
        disc.sqrt()
    };
    let root = if b.val() > 0.0 {
        req(d.val() <= tol, arb)?;
        if d.val() > 0.0 {
            T::zero()
        } else {
            -d / (b + sd)
        }
    } else {
        let r = (-b + sd) / dt;
        req(r.val() >= -1e-14, arb)?;
        if r.val() < 0.0 { T::zero() } else { r }
    };
    cfin(root, "calibrated CPI volatility")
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
    c: [U; 6],
    k_opt: Option<U>,
    cap: bool,
    norm: bool,
) -> U {
    let var = c[0] + c[1] * (s * 2.0) + s * s * dt;
    let vol = if var.val() > 0.0 {
        (var / tk).sqrt()
    } else {
        U::zero()
    };
    let fwd = c[2] * (c[3] + c[4] * s).exp();
    let (k, t) = (k_opt.unwrap_or(fwd), U::from_f64(tk));
    let tp = if norm {
        bachelier_price(fwd, k, c[5], t, U::one(), cap)
    } else {
        c[5]
    };
    black76_undiscounted(fwd, k, vol, t, cap) - tp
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
            let o = T::one();
            let corr = vec![
                vec![o, rho_nom_real, rho_nom_cpi],
                vec![rho_nom_real, o, rho_real_cpi],
                vec![rho_nom_cpi, rho_real_cpi, o],
            ];
            validate_correlation_matrix(&corr, 3)?;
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
        let ir = merge_sorted_knots(self.nominal_ir.knot_times(), self.real_ir.knot_times());
        merge_sorted_knots(&ir, self.cpi_index.knot_times())
    }

    fn max_rate(&self) -> f64 {
        self.nominal_ir
            .segments
            .iter()
            .chain(&self.real_ir.segments)
            .fold(1.0_f64, |m, s| {
                m.max(s.kappa.val().abs() * 2.0)
                    .max(s.alpha_rate.val().abs() * 2.0)
            })
    }

    /// Instantaneous deterministic drift $\gamma_r(u)$ of $z_r(u)$ under $\mathbb{Q}^{N_0}$.
    pub fn real_rate_drift(&self, u: f64) -> T {
        let (hn, an) = (self.nominal_ir.h(u), self.nominal_ir.alpha(u));
        let (hr, ar) = (self.real_ir.h(u), self.real_ir.alpha(u));
        -hr * ar * ar + self.rho_nom_real * hn * an * ar
            - self.rho_real_cpi * ar * self.sigma_cpi(u)
    }

    fn strip_bc(&self, a: f64, b: f64, big_t: f64, knots: &[f64], rate: f64) -> (T, T) {
        let (nir, rir) = (&self.nominal_ir, &self.real_ir);
        let (hn_t, hr_t) = (nir.h(big_t), rir.h(big_t));
        let [bc, cc] = integrate_arr(a, b, knots, rate, |u| {
            let (gn, gr) = (
                (hn_t - nir.h(u)) * nir.alpha(u),
                (hr_t - rir.h(u)) * rir.alpha(u),
            );
            [
                self.rho_nom_cpi * gn - self.rho_real_cpi * gr,
                gn * gn + gr * gr - self.rho_nom_real * gn * gr * 2.0,
            ]
        });
        (bc, cc)
    }

    fn quote_var(
        q: JyInflationOptionQuoteKind<T>,
        fwd: T,
        k: T,
        df: T,
        exp: f64,
        cap: bool,
        step: usize,
    ) -> CamResult<T> {
        let t = T::from_f64(exp);
        let und = match q {
            JyInflationOptionQuoteKind::BlackVol(v) => {
                let v = cpos(v, "Black vol > 0")?;
                return Ok(v * v * exp);
            }
            JyInflationOptionQuoteKind::NormalVol(v) => {
                bachelier_price(fwd, k, cpos(v, "Normal vol > 0")?, t, T::one(), cap)
            }
            JyInflationOptionQuoteKind::Price(pv) => cpos(pv, "quote price > 0")? / df,
        };
        let bv = implied_black_vol(fwd, k, t, und, cap).map_err(cal_err(step, "Black vol"))?;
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
            if (t1 - t0).abs() <= 1e-15 {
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
            let (hn0, hn1, hr0, hr1) = (nir.h(t0), nir.h(t1), rir.h(t0), rir.h(t1));
            let a_matrix = [[o, z, z], [z, o, z], [hn1 - hn0, -(hr1 - hr0), o]];
            let (rnr, rni, rri) = (self.rho_nom_real, self.rho_nom_cpi, self.rho_real_cpi);

            let [m_zr, conv_rem, cross, c01, c02, c12, c22] =
                integrate_arr(t0, t1, &self.knots(), self.max_rate(), |u| {
                    let (hn, an) = (nir.h(u), nir.alpha(u));
                    let (hr, ar, si) = (rir.h(u), rir.alpha(u), self.sigma_cpi(u));
                    let gr_d = -hr * ar * ar + rnr * hn * an * ar - rri * ar * si;
                    let (gn, gr) = ((hn1 - hn) * an, (hr1 - hr) * ar);
                    let c_rem = ((hn1 - hn) * (hn1 + hn) * an * an
                        - (hr1 - hr) * (hr1 + hr) * ar * ar)
                        * 0.5;
                    [
                        gr_d,
                        c_rem,
                        rni * hn * an * si - (hr1 - hr) * gr_d,
                        rnr * an * ar,
                        an * (gn - rnr * gr + rni * si),
                        ar * (rnr * gn - gr + rri * si),
                        gn * gn + gr * gr + si * si - rnr * gn * gr * 2.0
                            + si * (rni * gn - rri * gr) * 2.0,
                    ]
                });

            let c_base = ((hn1 - hn0) * (hn1 + hn0) * nir.zeta(t0)
                - (hr1 - hr0) * (hr1 + hr0) * rir.zeta(t0))
                * 0.5;
            let m_y = ((pn0 / pn1) * (pr1 / pr0)).ln()
                - (self.cpi_variance(t1) - self.cpi_variance(t0)) * 0.5
                + c_base
                + conv_rem
                + cross;
            let (c00, c11) = (nir.zeta(t1) - nir.zeta(t0), rir.zeta(t1) - rir.zeta(t0));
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
            Ok((step.mean_given(state0), step.covariance))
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
            cfin(state[2], "JY y_cpi")?;
            let pn = cpos(
                self.nominal_ir.try_discount_bond(nom, t, big_t, state[0])?,
                "P_n",
            )?;
            let pr = cpos(
                self.real_ir.try_discount_bond(real, t, big_t, state[1])?,
                "P_r",
            )?;
            Ok(self.cpi_spot(state[2]) * pr / pn)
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
            let r = self.forward_cpi(nom, real, t, maturity, state)? / self.base_cpi();
            Ok(r.powf(1.0 / maturity) - T::one())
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
            let k_g = cpos(T::one() + fixed_rate, "ZCIIS fixed_rate > -1")?.powf(maturity);
            let pn = self
                .nominal_ir
                .try_discount_bond(nom, t, maturity, state[0])?;
            let pr = self
                .real_ir
                .try_discount_bond(real, t, maturity, state[1])?;
            let diff = cfin(state[2], "y_cpi")?.exp() * pr - pn * k_g;
            Ok(cfin(notional, "notional")? * if receive_inflation { diff } else { -diff })
        })
    }

    /// Exact Gaussian JY YoY convexity adjustment exponent $C(t; S, T)$ for $0 \le t \le S \le T$.
    pub fn yoy_convexity_exponent(&self, t: f64, s: f64, big_t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t, s, false, "YoY 0 <= t <= S <= T")?;
            cwin(s, big_t, false, "YoY 0 <= t <= S <= T")?;
            if (s - t).abs() <= 1e-15 || (big_t - s).abs() <= 1e-15 {
                return Ok(T::zero());
            }
            let (nir, rir) = (&self.nominal_ir, &self.real_ir);
            let (hn_s, hr_s, hr_t) = (nir.h(s), rir.h(s), rir.h(big_t));
            let inner = integrate_piecewise_1d(t, s, &self.knots(), self.max_rate(), |u| {
                let (an, ar) = (nir.alpha(u), rir.alpha(u));
                (hr_s - rir.h(u)) * ar * ar
                    - self.rho_nom_real * (hn_s - nir.h(u)) * an * ar
                    - self.rho_real_cpi * ar * self.sigma_cpi(u)
            });
            Ok((hr_s - hr_t) * inner)
        })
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
            let c = self.yoy_convexity_exponent(t, s, big_t)?;
            let (nir, rir) = (&self.nominal_ir, &self.real_ir);
            let pn_s = cpos(nir.try_discount_bond(nom, t, s, state_ir[0])?, "P_n")?;
            let pn_t = cpos(nir.try_discount_bond(nom, t, big_t, state_ir[0])?, "P_n")?;
            let pr_s = cpos(rir.try_discount_bond(real, t, s, state_ir[1])?, "P_r")?;
            let pr_t = cpos(rir.try_discount_bond(real, t, big_t, state_ir[1])?, "P_r")?;
            Ok((pr_t / pn_t) / (pr_s / pn_s) * c.exp())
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
            let fwd = self.yoy_forward_ratio(nom, real, t, s, big_t, state_ir)?;
            let diff = fwd - T::one() - cfin(fixed_rate, "fixed_rate")?;
            let n = cfin(notional, "notional")?;
            Ok(n * accrual * pn_t * if receive_inflation { diff } else { -diff })
        })
    }

    /// Total log-variance $V_{\mathrm{YoY}}(S, T) = \mathrm{Var}^{\mathbb{Q}^T}[\ln(I(T)/I(S))]$ ($0 \le S < T$).
    pub fn yoy_option_variance(&self, s: f64, big_t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(s, big_t, true, "YoY option requires 0 <= S < T")?;
            let (nir, rir) = (&self.nominal_ir, &self.real_ir);
            let (knots, rate) = (self.knots(), self.max_rate());
            let (hn_s, hn_t, hr_s, hr_t) = (nir.h(s), nir.h(big_t), rir.h(s), rir.h(big_t));
            let (dhn, dhr) = (hn_t - hn_s, hr_t - hr_s);
            let pre = if s > 0.0 {
                let x =
                    integrate_piecewise_1d(0.0, s, &knots, rate, |u| nir.alpha(u) * rir.alpha(u));
                dhn * dhn * nir.zeta(s) + dhr * dhr * rir.zeta(s)
                    - self.rho_nom_real * dhn * dhr * x * 2.0
            } else {
                T::zero()
            };
            let post = integrate_piecewise_1d(s, big_t, &knots, rate, |u| {
                let gn = (hn_t - nir.h(u)) * nir.alpha(u);
                let gr = (hr_t - rir.h(u)) * rir.alpha(u);
                gn * gn + gr * gr - self.rho_nom_real * gn * gr * 2.0
                    + self.sigma_cpi(u) * (self.rho_nom_cpi * gn - self.rho_real_cpi * gr) * 2.0
            });
            let tot = pre + (self.cpi_variance(big_t) - self.cpi_variance(s)) + post;
            Ok(if tot.val() < 0.0 && tot.val() > -1e-14 {
                T::zero()
            } else {
                tot
            })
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
                return Ok((var / big_t).sqrt());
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
        k: T,
        cap: bool,
    ) -> CamResult<(T, T, T)> {
        let pn = cpos(nom.discount_factor(t), "nom DF")?;
        let fwd = if s == 0.0 {
            cpos(real.discount_factor(t), "real DF")? / pn
        } else {
            self.yoy_forward_ratio(nom, real, 0.0, s, t, [T::zero(); 2])?
        };
        let vol = self.yoy_option_black_vol(s, t)?;
        Ok((
            pn,
            fwd,
            black76_undiscounted(fwd, k, vol, T::from_f64(t), cap),
        ))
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
            let k = cpos(T::one() + strike_rate, "strike > -1")?.powf(maturity);
            let (pn, _, und) = self.option_eval(nom, real, 0.0, maturity, k, is_cap)?;
            Ok(cfin(notional, "notional")? * pn * und)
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
            let k = cpos(T::one() + strike_rate, "strike > -1")?.powf(maturity);
            let (_, fwd, und) = self.option_eval(nom, real, 0.0, maturity, k, is_cap)?;
            implied_normal_vol(fwd, k, T::from_f64(maturity), und, is_cap)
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
            let k = cpos(T::one() + strike_rate, "strike > -1")?;
            let (pn, _, und) = self.option_eval(nom, real, s, big_t, k, is_cap)?;
            Ok(cfin(notional, "notional")? * accrual * pn * und)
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
            let k = cpos(T::one() + strike_rate, "strike > -1")?;
            let (_, fwd, und) = self.option_eval(nom, real, s, big_t, k, is_cap)?;
            implied_normal_vol(fwd, k, T::from_f64(big_t), und, is_cap)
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
                    .map(|sr| cpos(T::one() + sr, "strike > -1").map(|x| x.powf(q.maturity)))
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
                let kg = q
                    .strike_rate
                    .map(|sr| cpos(T::one() + sr, "strike > -1"))
                    .transpose()?;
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
        let ir_k = merge_sorted_knots(nir.knot_times(), rir.knot_times());
        let rate = self.max_rate();
        let alpha_int = |a, b| integrate_piecewise_1d(a, b, &ir_k, rate, |u| rir.alpha(u));
        let mut vols: Vec<T> = Vec::with_capacity(strips.len());

        for (k, &(sk, tk, kg, cap, quote)) in strips.iter().enumerate() {
            let tp = if k == 0 { 0.0 } else { strips[k - 1].1 };
            let pn_s = cpos(nom.discount_factor(sk), "nom DF")?;
            let pn_t = cpos(nom.discount_factor(tk), "nom DF")?;
            let pr_s = cpos(real.discount_factor(sk), "real DF")?;
            let pr_t = cpos(real.discount_factor(tk), "real DF")?;
            let (hn_s, hn_t, hr_s, hr_t) = (nir.h(sk), nir.h(tk), rir.h(sk), rir.h(tk));
            let (dhn, dhr) = (hn_t - hn_s, hr_t - hr_s);

            let (mut v_prior, ir_conv) = if sk > 0.0 {
                let [x0s, ic] = integrate_arr(0.0, sk, &ir_k, rate, |u| {
                    let (an, ar) = (nir.alpha(u), rir.alpha(u));
                    let c = (hr_s - rir.h(u)) * ar * ar
                        - self.rho_nom_real * (hn_s - nir.h(u)) * an * ar;
                    [an * ar, c]
                });
                let vp = dhn * dhn * nir.zeta(sk) + dhr * dhr * rir.zeta(sk)
                    - self.rho_nom_real * dhn * dhr * x0s * 2.0;
                (vp, ic)
            } else {
                (T::zero(), T::zero())
            };

            let mut cpi_prior = T::zero();
            for (m, &sm) in vols.iter().enumerate() {
                let (ms, me) = (if m == 0 { 0.0 } else { strips[m - 1].1 }, strips[m].1);
                let (va, cb) = (ms.max(sk), me.min(sk));
                if me > va {
                    let (bm, cm) = self.strip_bc(va, me, tk, &ir_k, rate);
                    v_prior += sm * sm * (me - va) + bm * (sm * 2.0) + cm;
                }
                if cb > ms {
                    cpi_prior -= self.rho_real_cpi * sm * alpha_int(ms, cb);
                }
            }

            let act_s = tp.max(sk);
            let (b_c, c_c) = self.strip_bc(act_s, tk, tk, &ir_k, rate);
            let growth = (pr_t / pn_t) / (pr_s / pn_s);
            let c_base = (hr_s - hr_t) * (ir_conv + cpi_prior);
            let c_slope = if sk > tp {
                -(hr_s - hr_t) * self.rho_real_cpi * alpha_int(tp, sk)
            } else {
                T::zero()
            };

            let s_k = if matches!(quote, JyInflationOptionQuoteKind::BlackVol(_))
                || (c_slope.val() == 0.0 && !c_slope.has_nonzero_derivative_lanes())
            {
                let fwd = growth * c_base.exp();
                let tv = Self::quote_var(quote, fwd, kg.unwrap_or(fwd), pn_t, tk, cap, k)?;
                solve_strip_quad(tk - act_s, b_c, v_prior + c_c - tv, tv.val(), k, tk)?
            } else {
                let (norm, qp) = match quote {
                    JyInflationOptionQuoteKind::NormalVol(v) => (true, cpos(v, "Normal vol > 0")?),
                    JyInflationOptionQuoteKind::Price(pv) => (false, cpos(pv, "price > 0")? / pn_t),
                    JyInflationOptionQuoteKind::BlackVol(_) => unreachable!(),
                };
                let (c_t, dt) = (
                    [v_prior + c_c, b_c, growth, c_base, c_slope, qp],
                    tk - act_s,
                );
                let res = |s: T| yoy_res(s, tk, dt, c_t, kg, cap, norm);
                let (c_f, k_f) = (c_t.map(Real::val), kg.map(Real::val));
                let res_f = |x: f64| yoy_res(x, tk, dt, c_f, k_f, cap, norm);
                let s_vtx = (-c_f[1] / dt).max(0.0);
                let (r0, rv) = (res_f(0.0), res_f(s_vtx));
                let (s_lo, r_lo) = if rv < r0 { (s_vtx, rv) } else { (0.0, r0) };
                req(
                    r_lo <= 1e-14,
                    E::CalendarArbitrage {
                        step: k,
                        expiry: tk,
                    },
                )?;
                if r_lo >= -1e-15 {
                    if s_lo == 0.0 {
                        T::zero()
                    } else {
                        (-b_c / dt).max_val(T::zero())
                    }
                } else {
                    let mut hi = (s_lo + 0.05).max(s_lo * 1.5);
                    while res_f(hi) < 0.0 && hi < 20.0 {
                        hi *= 2.0;
                    }
                    let s_star = brent_solve(res_f, s_lo, hi, 1e-13, 200)
                        .map_err(cal_err(k, "coupled YoY solve"))?;
                    let var = c_t[0] + c_t[1] * (2.0 * s_star) + T::from_f64(s_star * s_star * dt);
                    let vol = (var / tk).sqrt();
                    let sqt = tk.sqrt();
                    let dvol_ds = (c_t[1] + T::from_f64(s_star * dt)) / (vol * tk);
                    let fwd = c_t[2] * (c_t[3] + c_t[4] * s_star).exp();
                    let dfwd_ds = fwd * c_t[4];
                    let fx_t = if let Some(k_st) = kg {
                        let vs = vol * sqt;
                        let d1 = ((fwd / k_st).ln() + vs * vs * 0.5) / vs;
                        let d_blk = if cap {
                            d1.norm_cdf()
                        } else {
                            -(-d1).norm_cdf()
                        };
                        let d_tp = if norm {
                            let dn = (fwd - k_st) / (c_t[5] * sqt);
                            if cap {
                                dn.norm_cdf()
                            } else {
                                -(-dn).norm_cdf()
                            }
                        } else {
                            T::zero()
                        };
                        (d_blk - d_tp) * dfwd_ds + fwd * sqt * d1.norm_pdf() * dvol_ds
                    } else {
                        let h = vol * (0.5 * sqt);
                        (h.norm_cdf() * 2.0 - T::one()) * dfwd_ds
                            + fwd * sqt * h.norm_pdf() * dvol_ds
                    };
                    let (c_d2, k_d2) = (c_f.map(Dual2::from_value), k_f.map(Dual2::from_value));
                    let jet = yoy_res(
                        Dual2::<1>::variable(s_star, 0),
                        tk,
                        dt,
                        c_d2,
                        k_d2,
                        cap,
                        norm,
                    );
                    try_ift_lift_1d(s_star, res, fx_t, jet.d2[0][0])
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

fn smooth_softplus<T: Real>(x: T, eps: f64) -> T {
    let u = x / eps;
    match u.val() {
        v if v > 40.0 => x,
        v if v < -40.0 => T::zero(),
        v if v >= 0.0 => x + (-u).exp().ln_1p() * eps,
        _ => u.exp().ln_1p() * eps,
    }
}

fn smooth_quintic<T: Real>(x: T, lo: f64, hi: f64) -> T {
    if x.val() <= lo {
        return T::zero();
    }
    if x.val() >= hi {
        return T::one();
    }
    let u = (x - lo) / (hi - lo);
    let u2 = u * u;
    u2 * u * (T::from_f64(10.0) - u * 15.0 + u2 * 6.0)
}

fn neg_log_norm_cdf<T: Real>(x: T) -> T {
    if x.val() >= -25.0 {
        return -x.norm_cdf().ln();
    }
    let ax = -x;
    T::from_f64(0.5) * ax * ax + (ax * std::f64::consts::TAU.sqrt()).ln()
        - (-(T::one() / (ax * ax))).ln_1p()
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
                    .any(|q| !q.all_lanes_finite() || q.val() <= 0.0 || q.val() > 1.0 + 1e-14)
                    && !survival_probs
                        .windows(2)
                        .any(|w| w[1].val() > w[0].val() + 1e-14),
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
                let ok0 = (survival_probs[0].val() - 1.0).abs() <= 1e-14 && pillar_times.len() >= 2;
                req(
                    ok0,
                    E::InvalidKnotTimes("CIR++ Q(0)=1 and >= 1 positive pillar"),
                )?;
                (pillar_times[1..].to_vec(), survival_probs[1..].to_vec())
            } else {
                (pillar_times, survival_probs)
            };

            let (mut ch, mut hr, mut prev_t, mut prev_h) =
                (Vec::new(), Vec::new(), 0.0_f64, T::zero());
            for (&ti, &qi) in pt.iter().zip(&sp) {
                let hi = -qi.ln();
                hr.push((hi - prev_h) / (ti - prev_t));
                ch.push(hi);
                (prev_t, prev_h) = (ti, hi);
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
            Ok((-self.kappa * self.theta * r.integral, r.b))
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
            Ok((la - b * y).exp())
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
            if idx == 0 {
                return Ok(self.hazard_rates[0] * t);
            }
            let k = (idx - 1).min(self.pillar_times.len() - 1);
            let r = self.hazard_rates[idx.min(self.hazard_rates.len() - 1)];
            Ok(self.cum_hazards[k] + r * (t - self.pillar_times[k]))
        })
    }

    /// Interpolated market survival probability $Q_{\mathrm{mkt}}(0, T)$.
    pub fn market_survival_probability(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| Ok((-self.market_cumulative_hazard(t)?).exp()))
    }

    /// Piecewise-constant market instantaneous forward hazard rate $h_{\mathrm{mkt}}(t)$.
    pub fn market_hazard_rate(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, t, false, "hazard rate time >= 0")?;
            let idx = self.pillar_times.partition_point(|&pt| pt <= t);
            Ok(self.hazard_rates[idx.min(self.hazard_rates.len() - 1)])
        })
    }

    /// Integrated deterministic shift $\Psi(t_0, t_1) = \int_{t_0}^{t_1}\psi(u)\,du$ fitting
    /// $S(0, T \mid y_0) = Q_{\mathrm{mkt}}(0, T)$ identically at $t = 0$.
    pub fn integrated_shift(&self, t0: f64, t1: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t0, t1, false, "CIR++ shift requires 0 <= t0 <= t1")?;
            if (t1 - t0).abs() <= 1e-15 {
                return Ok(T::zero());
            }
            let psi = |t: f64| -> CamResult<T> {
                if t == 0.0 {
                    return Ok(T::zero());
                }
                let (la, b) = self.cir_log_a_and_b(0.0, t)?;
                Ok(self.market_cumulative_hazard(t)? + la - b * self.y0)
            };
            Ok(psi(t1)? - psi(t0)?)
        })
    }

    /// Instantaneous deterministic shift $\psi(t) = h_{\mathrm{mkt}}(t) - \kappa\theta B(t) - B'(t) y_0$.
    pub fn instantaneous_shift(&self, t: f64) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(0.0, t, false, "CIR++ shift time >= 0")?;
            let r = cir_riccati(self.kappa, self.sigma, T::from_f64(t))
                .map_err(|_| E::NonFiniteInput("CIR Riccati out of range"))?;
            Ok(self.market_hazard_rate(t)? - self.kappa * self.theta * r.b - r.b_prime * self.y0)
        })
    }

    /// Conditional survival probability $S(t, T \mid y_t) = \exp(-\Psi(t, T)) P_{\mathrm{CIR}}(t, T; y_t)$.
    pub fn survival_probability(&self, t: f64, big_t: f64, y_t: T) -> CamResult<T> {
        TapeScope::rollback_on_err(|| {
            cwin(t, big_t, false, "CIR++ survival requires 0 <= t <= T")?;
            let y = cfin(y_t, "CIR++ y_t")?;
            if (big_t - t).abs() <= 1e-15 {
                return Ok(T::one());
            }
            let (la, b) = self.cir_log_a_and_b(t, big_t)?;
            Ok((-self.integrated_shift(t, big_t)? + la - b * y).exp())
        })
    }

    /// Positivity-preserving path step `(y_next, integrated_lambda_step)` using Andersen QE.
    pub fn step(&self, t0: f64, t1: f64, y_t0: T, z: T) -> CamResult<(T, T)> {
        self.step_with_scheme(t0, t1, y_t0, z, CirppDiscretization::AndersenQe)
    }

    /// Positivity-preserving `<T: Real>` path step `(y_next, integrated_lambda_step)` over $[t_0, t_1]$
    /// with smooth threshold blending so AD derivatives never jump across zero.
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
            if dt <= 1e-15 {
                return Ok((y_t0, T::zero()));
            }
            let y_next = match scheme {
                CirppDiscretization::AndersenQe => {
                    let k_dt = self.kappa * dt;
                    let (e, one_m_e) = ((-k_dt).exp(), -(-k_dt).exp_m1());
                    let m = y_t0 * e + self.theta * one_m_e;
                    let vf = (decay_ratio(k_dt) * dt) * (y_t0 * e + self.theta * (one_m_e * 0.5));
                    let sm = self.sigma * vf.sqrt() / m;
                    let psi = sm * sm;
                    let quad = || {
                        let tmp = T::from_f64(2.0) - psi;
                        let r = sm / (tmp + (tmp * 2.0).sqrt()).sqrt();
                        let u = T::one() + r * z;
                        (m / (T::one() + r * r)) * u * u
                    };
                    let exp_b = || {
                        let omp = T::from_f64(2.0) / (psi + T::one());
                        (m / omp) * smooth_softplus(omp.ln() + neg_log_norm_cdf(-z), 1e-3)
                    };
                    if psi.val() <= 1.2 {
                        quad()
                    } else if psi.val() >= 1.8 {
                        exp_b()
                    } else {
                        let w = smooth_quintic(psi, 1.2, 1.8);
                        quad() * (T::one() - w) + exp_b() * w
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
                    smooth_softplus(y_raw - 1e-10, (1e-4 * self.theta.val().max(1e-4)).max(1e-8))
                        + 1e-10
                }
            };
            Ok((
                y_next,
                (y_t0 + y_next) * (0.5 * dt) + self.integrated_shift(t0, t1)?,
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
        let q = self.market_survival_probability(cds.start_time)?;
        Ok(cds.notional
            * (T::one() - cds.recovery_rate)
            * dc.discount_factor(cds.start_time)
            * (T::one() - q))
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
                let dp = s_p - s_i;
                prot += lgd * df_m * dp;
                rpv01 += (df_i * s_i + df_m * dp * 0.5) * tau;
                (t_p, s_p) = (ti, s_i);
            }
            cpos(rpv01, "CDS RPV01 > 0")?;
            let buyer = cds.notional * (prot - cds.spread * rpv01);
            Ok(CdsValuation {
                protection_leg_pv: cds.notional * prot,
                risky_pv01: rpv01,
                fair_spread: prot / rpv01,
                npv: if buy_protection { buyer } else { -buyer },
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
            if exp < 1e-14 || self.sigma.val() < 1e-12 {
                return Ok((if is_payer { fwd.npv } else { -fwd.npv }).max_val(T::zero()) + fep);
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
            let (c1, mut terms, mut min_b) = (cd[0].0, Vec::with_capacity(n), f64::INFINITY);
            for i in 0..n {
                let g = cd[i].0 + cd[i].1 - if i + 1 < n { cd[i + 1].0 } else { T::zero() };
                req(
                    g.val() >= -1e-14,
                    E::NonFiniteInput("CDS Jamshidian weights >= 0"),
                )?;
                let ti = cds.payment_times[i];
                let (la, b) = self.cir_log_a_and_b(exp, ti)?;
                min_b = min_b.min(b.val());
                let ab = (la - self.integrated_shift(exp, ti)?).exp();
                terms.push((g, ab, b, self.market_survival_probability(ti)?));
            }
            let payoff = |rec: T| if is_payer { (rec + fwd.npv).max_val(T::zero()) } else { rec } + fep;
            if c1.val() <= 0.0 {
                return Ok(if is_payer {
                    fep
                } else {
                    (-fwd.npv).max_val(T::zero()) + fep
                });
            }
            let at0 = terms.iter().fold(T::zero(), |a, &(g, ab, _, _)| a + g * ab);
            if at0.val() <= c1.val() {
                return Ok(payoff(T::zero()));
            }

            let f = |y: T| {
                terms
                    .iter()
                    .fold(T::zero(), |s, &(g, a, b, _)| s + g * a * (-b * y).exp())
                    - c1
            };
            let mut hi = if min_b > 0.0 {
                (1.0 / min_b).clamp(0.25, 1e6)
            } else {
                0.25
            };
            let f_val = |y: f64| {
                terms.iter().fold(-c1.val(), |s, &(g, a, b, _)| {
                    s + g.val() * a.val() * (-b.val() * y).exp()
                })
            };
            while f_val(hi) > 0.0 && hi < 1e8 {
                hi *= 2.0;
            }
            let derivs = |y: f64| {
                terms
                    .iter()
                    .fold((T::zero(), 0.0), |(fx, fxx), &(g, a, b, _)| {
                        let t = g * a * (-b * T::from_f64(y)).exp();
                        (fx - t * b, fxx + t.val() * b.val() * b.val())
                    })
            };
            let y_star = brent_solve_ad_analytic(f, derivs, 0.0, hi, 1e-13, 200)?;

            let sig2 = self.sigma * self.sigma;
            let gam = (self.kappa * self.kappa + sig2 * 2.0).sqrt();
            let rho_eg = gam * 2.0 / (sig2 * (-(-gam * exp).exp_m1()));
            let rho = rho_eg * (-gam * exp).exp();
            let (psi_b, df, ncp_n) = (
                (self.kappa + gam) / sig2,
                self.kappa * self.theta * 4.0 / sig2,
                rho * rho_eg * self.y0 * 2.0,
            );
            let rec_s = terms.iter().fold(T::zero(), |acc, &(g, _, b, q)| {
                let d = rho + psi_b + b;
                acc + g * q * nc_chi2_cdf(df, ncp_n / d, y_star * d * 2.0)
            });
            let d0 = rho + psi_b;
            let rec_t = rec_s - c1 * q_e * nc_chi2_cdf(df, ncp_n / d0, y_star * d0 * 2.0);
            Ok(payoff((cds.notional * df_e * rec_t).max_val(T::zero())))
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
            Ok(cds.notional * fwd.risky_pv01 * b + self.fep_pv(dc, cds, is_payer, knocks_out)?)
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
            let ok = full_curves.num_ir_curves() == self.full_num_currencies;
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
            Ok(map.iter().map(|&idx| full_state[idx]).collect())
        })
    }

    /// Extracts marginal `(mean, covariance)` matching the projected model from full-model moments.
    pub fn project_mean_and_covariance(
        &self,
        full_mean: &[T],
        full_cov: &[T],
    ) -> CamResult<(Vec<T>, Vec<T>)> {
        TapeScope::rollback_on_err(|| {
            let (d, map) = (self.full_state_dim, &self.state_embedding_map);
            let ok = full_mean.len() == d && full_cov.len() == d * d;
            req(
                ok,
                E::ParameterLengthMismatch("full moment dimensions mismatch"),
            )?;
            let dp = map.len();
            let mean = map.iter().map(|&i| full_mean[i]).collect();
            let mut cov = vec![T::zero(); dp * dp];
            for (r, &fi) in map.iter().enumerate() {
                for (c, &fj) in map.iter().enumerate() {
                    cov[r * dp + c] = full_cov[fi * d + fj];
                }
            }
            Ok((mean, cov))
        })
    }
}
