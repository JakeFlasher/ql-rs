use ql_ad::Real;
use ql_math::ou_moments::decay_ratio;
use ql_vol::bachelier_price;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CmsSpreadSpec<T: Real> {
    pub fixing_time: T,
    pub payment_time: T,
    pub accrual_factor: T,
    pub discount_df: T,
    pub gearing1: T,
    pub gearing2: T,
    pub spread: T,
    pub swap_rate1: T,
    pub swap_rate2: T,
    pub vol1: T,
    pub vol2: T,
    pub rho: T,
    pub shift1: T,
    pub shift2: T,
    pub mean_reversion: T,
    pub annuity1: T,
    pub annuity2: T,
    pub swap_tenor1: f64,
    pub swap_tenor2: f64,
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LognormalCmsSpreadPricer;
impl LognormalCmsSpreadPricer {
    /// Exact $\int_0^1 \xi^k e^{-x \xi}\,d\xi$ for $k = 1..=4$, smooth across $x = 0$.
    fn exp_moments_1_to_4<T: Real>(x: T) -> [T; 4] {
        if x.val().abs() < 1.0 {
            let mut out = [T::zero(); 4];
            let mut term = T::one();
            for n in 0..=18 {
                for (k_idx, slot) in out.iter_mut().enumerate() {
                    *slot += term / ((n + k_idx + 2) as f64);
                }
                term *= -x / ((n + 1) as f64);
            }
            out
        } else {
            let ex = (-x).exp();
            let m0 = (T::one() - ex) / x;
            let m1 = (m0 - ex) / x;
            let m2 = (m1 * 2.0 - ex) / x;
            let m3 = (m2 * 3.0 - ex) / x;
            let m4 = (m3 * 4.0 - ex) / x;
            [m1, m2, m3, m4]
        }
    }

    /// Linear-TSR CMS convexity & payment-timing coefficient
    /// $g'(S)/g(S) = P'(T_f, T_p)/P(T_f, T_p) - A'(S)/A(S)$ under flat swap yield $S$
    /// and Hull–White mean reversion $a$. Reduces to $-A'(S)/A(S) - \Delta t$ as $a \to 0$
    /// (and $U/2 - \Delta t$ as $S, a \to 0$).
    fn convexity_factor<T: Real>(a: T, tenor: f64, swap_rate: T, dt: T) -> T {
        if tenor <= 0.0 || !tenor.is_finite() {
            return T::zero();
        }
        let u = T::from_f64(tenor);
        let x = swap_rate * u;
        let y = a * u;
        let annuity = u * decay_ratio(x);
        let g_u = u * decay_ratio(y);
        let elapsed = dt.max_val(T::zero());
        let g_dt = elapsed * decay_ratio(a * elapsed);
        let integral = if y.val().abs() < 1e-3 {
            let [m1, m2, m3, m4] = Self::exp_moments_1_to_4(x);
            u * u * (m1 - y * (m2 * 0.5 - y * (m3 / 6.0 - y * (m4 / 24.0))))
        } else {
            u * u * (decay_ratio(x) - decay_ratio(x + y)) / y
        };
        let g_bar = integral / annuity;
        let denom = g_bar + (-x).exp() * (g_u - g_bar);
        annuity * (g_bar - g_dt) / denom
    }

    fn adjusted_rates<T: Real>(s: &CmsSpreadSpec<T>) -> (T, T) {
        let tf = s.fixing_time.max_val(T::zero());
        let dt = (s.payment_time - s.fixing_time).max_val(T::zero());
        let c1 = Self::convexity_factor(s.mean_reversion, s.swap_tenor1, s.swap_rate1, dt);
        let c2 = Self::convexity_factor(s.mean_reversion, s.swap_tenor2, s.swap_rate2, dt);
        let z1 = s.swap_rate1 + s.shift1;
        let z2 = s.swap_rate2 + s.shift2;
        (
            s.swap_rate1 + z1 * z1 * s.vol1 * s.vol1 * tf * c1,
            s.swap_rate2 + z2 * z2 * s.vol2 * s.vol2 * tf * c2,
        )
    }

    fn forward<T: Real>(s: &CmsSpreadSpec<T>) -> T {
        let (m1, m2) = Self::adjusted_rates(s);
        s.gearing1 * m1 - s.gearing2 * m2 + s.spread
    }

    /// First-order Bachelier-equivalent normal standard deviation of the spread
    /// $g_1 S_1 - g_2 S_2 + b$, scaling the relative shifted-lognormal vols
    /// `vol1`, `vol2` by the adjusted shifted forwards $(m_i + \text{shift}_i)_+$.
    fn normal_vol<T: Real>(s: &CmsSpreadSpec<T>) -> T {
        let t = s.fixing_time.max_val(T::zero());
        let (m1, m2) = Self::adjusted_rates(s);
        let sig1 = (m1 + s.shift1).max_val(T::zero()) * s.vol1;
        let sig2 = (m2 + s.shift2).max_val(T::zero()) * s.vol2;
        let rho = s.rho.max_val(T::from_f64(-1.0)).min_val(T::from_f64(1.0));
        (s.gearing1 * s.gearing1 * sig1 * sig1 + s.gearing2 * s.gearing2 * sig2 * sig2
            - s.gearing1 * s.gearing2 * rho * sig1 * sig2 * 2.0)
            .max_val(T::zero())
            .sqrt()
            * t.sqrt()
    }

    pub fn coupon_rate_and_pv<T: Real>(s: &CmsSpreadSpec<T>) -> (T, T) {
        let x = Self::forward(s);
        (x, s.discount_df * s.accrual_factor * x)
    }

    pub fn caplet_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T) -> T {
        Self::lognormal_caplet_pv(s, strike)
    }

    pub fn floorlet_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T) -> T {
        // Put-call parity is exact for the same shifted-lognormal law and
        // avoids introducing a second, independently approximated quadrature.
        Self::caplet_pv(s, strike) - s.discount_df * s.accrual_factor * (Self::forward(s) - strike)
    }

    pub fn collar_pv<T: Real>(s: &CmsSpreadSpec<T>, cap_strike: T, floor_strike: T) -> T {
        Self::caplet_pv(s, cap_strike) - Self::floorlet_pv(s, floor_strike)
    }

    pub fn bachelier_spread_option_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T, is_cap: bool) -> T {
        s.discount_df
            * s.accrual_factor
            * bachelier_price(
                Self::forward(s),
                strike,
                Self::normal_vol(s),
                T::one(),
                T::one(),
                is_cap,
            )
    }

    pub fn lognormal_caplet_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T) -> T {
        // Brigo--Mercurio conditional shifted-lognormal quadrature.  The
        // 8-point Gauss--Hermite rule is used symmetrically; this keeps all
        // arithmetic generic in T for exact AD Greeks.
        const X: [f64; 8] = [
            -2.930_637_420_257_244,
            -1.981_656_756_695_843,
            -1.157_193_712_446_78,
            -0.381_186_990_207_322_1,
            0.381_186_990_207_322_1,
            1.157_193_712_446_78,
            1.981_656_756_695_843,
            2.930_637_420_257_244,
        ];
        const W: [f64; 8] = [
            0.000_199_604_072_211_367_6,
            0.017_077_983_007_413_48,
            0.207_802_325_814_891_9,
            0.661_147_012_558_241_3,
            0.661_147_012_558_241_3,
            0.207_802_325_814_891_9,
            0.017_077_983_007_413_48,
            0.000_199_604_072_211_367_6,
        ];
        let tf = s.fixing_time.max_val(T::zero());
        let sqt = tf.sqrt();
        let (m1, m2) = Self::adjusted_rates(s);
        let z1 = (m1 + s.shift1).max_val(T::from_f64(1e-12));
        let z2 = (m2 + s.shift2).max_val(T::from_f64(1e-12));
        let rho = s
            .rho
            .max_val(T::from_f64(-0.999_999))
            .min_val(T::from_f64(0.999_999));
        let one_minus_rho2 = (T::one() - rho * rho).max_val(T::zero());
        let rt = one_minus_rho2.sqrt();
        let vol2_sqt = s.vol2 * sqt;
        let half_vol2_sq_tf = s.vol2 * s.vol2 * (tf * 0.5);
        let rho_vol1_sqt = rho * s.vol1 * sqt;
        let half_rho_vol1_sq_tf = rho * rho * s.vol1 * s.vol1 * (tf * 0.5);
        let sigma_cond = s.vol1.abs() * rt * sqt;
        let half_vol1_rt_sq_tf = s.vol1 * s.vol1 * one_minus_rho2 * (tf * 0.5);
        let strike_base = strike - s.spread + s.gearing1 * s.shift1;
        let sqrt2 = 2.0_f64.sqrt();
        let sqrt_pi = std::f64::consts::PI.sqrt();
        let mut value = T::zero();
        for i in 0..X.len() {
            let z = T::from_f64(X[i] * sqrt2);
            // Condition on the second swap rate.  The remaining first-rate
            // shock is integrated analytically as a shifted Black call (for
            // gearing1 > 0) or shifted Black put (for gearing1 < 0).
            let s2 = z2 * (vol2_sqt * z - half_vol2_sq_tf).exp() - s.shift2;
            let y1_mean = z1 * (rho_vol1_sqt * z - half_rho_vol1_sq_tf).exp();
            let keff = strike_base + s.gearing2 * s2;
            let inner = if s.gearing1.val() > 0.0 {
                let f1 = s.gearing1 * y1_mean;
                if keff.val() <= 0.0 {
                    f1 - keff
                } else if sigma_cond.val() <= 1e-12 {
                    (f1 - keff).max_val(T::zero())
                } else {
                    let d1 = ((f1 / keff).ln() + half_vol1_rt_sq_tf) / sigma_cond;
                    let d2 = d1 - sigma_cond;
                    f1 * d1.norm_cdf() - keff * d2.norm_cdf()
                }
            } else if s.gearing1.val() < 0.0 {
                let p1 = (-s.gearing1) * y1_mean;
                let k_put = -keff;
                if k_put.val() <= 0.0 {
                    T::zero()
                } else if sigma_cond.val() <= 1e-12 {
                    (k_put - p1).max_val(T::zero())
                } else {
                    let d1 = ((p1 / k_put).ln() + half_vol1_rt_sq_tf) / sigma_cond;
                    let d2 = d1 - sigma_cond;
                    k_put * (-d2).norm_cdf() - p1 * (-d1).norm_cdf()
                }
            } else {
                (-keff).max_val(T::zero())
            };
            value += T::from_f64(W[i] / sqrt_pi) * inner.max_val(T::zero());
        }
        s.discount_df * s.accrual_factor * value
    }
}
