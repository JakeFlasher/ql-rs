use crate::{CmsSpreadError, CmsSpreadIntegration, CmsSpreadLaw, CmsSpreadModel};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::ou_moments::{decay_ratio, exponential_b};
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

/// The spread is `gearing1 * S1 - gearing2 * S2 + spread`. Relative vols
/// apply to the shifted rates. Lognormal option methods return NaN on an
/// invalid joint law, unsupported boundary risk or failed integration.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct LognormalCmsSpreadPricer;
impl LognormalCmsSpreadPricer {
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
        // Integration by parts gives A * S * g_bar + exp(-x) * B(a,U)
        // = U * decay_ratio(x+y). Use the shared OU integral at a = 0.
        let rate = decay_ratio(x);
        let joint = decay_ratio(x + y);
        if y.val() > 0.5 {
            // Keep the remaining -1/a when both loadings saturate at 1/a.
            ((-a * dt).exp() * rate / joint - 1.) / a
        } else {
            (u * exponential_b(x, y, 1.) - dt * decay_ratio(a * dt) * rate) / joint
        }
    }

    fn law<T: Real>(s: &CmsSpreadSpec<T>) -> CmsSpreadLaw<T> {
        let tf = s.fixing_time.max_val(T::zero());
        let dt = (s.payment_time - s.fixing_time).max_val(T::zero());
        let adjusted = |tenor, rate: T, shift, vol| {
            let c = Self::convexity_factor(s.mean_reversion, tenor, rate, dt);
            let z = rate + shift;
            rate + T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [z, z, vol, vol, tf, c])])
        };
        let means = [
            adjusted(s.swap_tenor1, s.swap_rate1, s.shift1, s.vol1),
            adjusted(s.swap_tenor2, s.swap_rate2, s.shift2, s.vol2),
        ];
        let shifts = [s.shift1, s.shift2];
        // Absorb the active expiry in the widths as the shared clock is f64.
        let root = if tf.val() == 0. { T::zero() } else { tf.sqrt() };
        let mut annual_vols = [s.vol1 * root, s.vol2 * root];
        for i in 0..2 {
            let z = means[i] + shifts[i];
            if z.val() == 0. && !z.has_nonzero_derivative_lanes() {
                annual_vols[i] = T::zero();
            }
        }
        CmsSpreadLaw {
            means,
            annual_vols,
            weights: [s.gearing1, -s.gearing2],
            spread: s.spread,
            expiry: 1.,
            correlation: s.rho,
            model: CmsSpreadModel::ShiftedLognormal { shifts },
        }
    }

    fn pv<T: Real>(s: &CmsSpreadSpec<T>, rate: T) -> T {
        T::sum_products(&[(
            ScaledJetCoeff::from_f64(1.),
            [s.discount_df, s.accrual_factor, rate],
        )])
    }

    fn option_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T, call: bool, floor: Option<T>) -> T {
        TapeScope::rollback_on_err(|| {
            let law = Self::law(s);
            let option = |strike, call| {
                law.price(strike, call, false, CmsSpreadIntegration::default())
                    .map(|p| p.option_rate)
            };
            let mut rate = option(strike, call)?;
            if let Some(k) = floor {
                rate -= option(k, false)?;
            }
            let pv = Self::pv(s, rate);
            pv.all_lanes_finite()
                .then_some(pv)
                .ok_or(CmsSpreadError::Numerical)
        })
        .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }

    pub fn coupon_rate_and_pv<T: Real>(s: &CmsSpreadSpec<T>) -> (T, T) {
        let x = Self::law(s).mean();
        (x, Self::pv(s, x))
    }

    pub fn caplet_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T) -> T {
        Self::lognormal_caplet_pv(s, strike)
    }

    pub fn floorlet_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T) -> T {
        Self::option_pv(s, strike, false, None)
    }

    pub fn collar_pv<T: Real>(s: &CmsSpreadSpec<T>, cap_strike: T, floor_strike: T) -> T {
        Self::option_pv(s, cap_strike, true, Some(floor_strike))
    }

    /// The normal approximation uses shifted, convexity-adjusted forwards.
    pub fn bachelier_spread_option_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T, is_cap: bool) -> T {
        let law = Self::law(s);
        let width = |i: usize, shift: T| {
            let z = (law.means[i] + shift).max_val(T::zero());
            T::sum_products(&[(
                ScaledJetCoeff::from_f64(1.),
                [law.weights[i], z, law.annual_vols[i]],
            )])
        };
        let rho = s.rho.max_val(-T::one()).min_val(T::one());
        let sd =
            ql_math::correlated_difference_std_dev(width(0, s.shift1), -width(1, s.shift2), rho);
        bachelier_price(
            law.mean(),
            strike,
            sd,
            T::one(),
            s.discount_df * s.accrual_factor,
            is_cap,
        )
    }

    pub fn lognormal_caplet_pv<T: Real>(s: &CmsSpreadSpec<T>, strike: T) -> T {
        Self::option_pv(s, strike, true, None)
    }
}
