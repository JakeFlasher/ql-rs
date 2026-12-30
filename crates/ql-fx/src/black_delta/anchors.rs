//! Three absolute-volatility quotes and their explicit strike coordinates.
use super::{
    FxAtmConvention, FxDeltaCalculator, FxDeltaConvention, FxDeltaError, FxOptionSide, log_ratio,
    positive,
};
use ql_ad::Real;
use ql_vol::black76_price;
#[derive(Clone, Debug)]
pub struct FxVvAnchors<T: Real = f64> {
    spot: T,
    domestic_df: T,
    foreign_df: T,
    forward: T,
    expiry: f64,
    strikes: [T; 3],
    vols: [T; 3],
}
impl<T: Real> FxVvAnchors<T> {
    /// Arrays are in 25-delta put, ATM, 25-delta call order; vols are annual outrights.
    pub fn new(
        spot: T,
        domestic_df: T,
        foreign_df: T,
        expiry: f64,
        vols: [T; 3],
        conventions: [FxDeltaConvention; 3],
        atm: FxAtmConvention,
    ) -> Result<Self, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !expiry.is_finite() || expiry <= 0. {
                return Err(FxDeltaError::InvalidInput);
            }
            let calc = |i: usize, side| {
                FxDeltaCalculator::new(
                    side,
                    conventions[i],
                    spot,
                    domestic_df,
                    foreign_df,
                    vols[i] * expiry.sqrt(),
                )
            };
            let strikes = [
                calc(0, FxOptionSide::Put)?.strike_from_delta(T::from_f64(-0.25))?,
                calc(1, FxOptionSide::Call)?.atm_strike(atm)?,
                calc(2, FxOptionSide::Call)?.strike_from_delta(T::from_f64(0.25))?,
            ];
            Self::from_strikes(spot, domestic_df, foreign_df, expiry, strikes, vols)
        })
    }
    pub fn from_strikes(
        spot: T,
        domestic_df: T,
        foreign_df: T,
        expiry: f64,
        strikes: [T; 3],
        vols: [T; 3],
    ) -> Result<Self, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !positive(spot)
                || !positive(domestic_df)
                || !positive(foreign_df)
                || !expiry.is_finite()
                || expiry <= 0.
                || vols.iter().any(|v| !v.all_lanes_finite() || v.val() < 0.)
            {
                return Err(FxDeltaError::InvalidInput);
            }
            let f = FxDeltaCalculator::new(
                FxOptionSide::Call,
                FxDeltaConvention::Forward,
                spot,
                domestic_df,
                foreign_df,
                T::zero(),
            )?
            .forward();
            if !strikes.into_iter().all(positive)
                || strikes.windows(2).any(|k| k[0].val() >= k[1].val())
                || !positive(vols[1] * expiry.sqrt())
            {
                return Err(FxDeltaError::SingularAnchors);
            }
            Ok(Self {
                spot,
                domestic_df,
                foreign_df,
                forward: f,
                expiry,
                strikes,
                vols,
            })
        })
    }
    pub fn spot(&self) -> T {
        self.spot
    }
    pub fn domestic_df(&self) -> T {
        self.domestic_df
    }
    pub fn foreign_df(&self) -> T {
        self.foreign_df
    }
    pub fn forward(&self) -> T {
        self.forward
    }
    pub fn expiry(&self) -> f64 {
        self.expiry
    }
    pub fn strikes(&self) -> [T; 3] {
        self.strikes
    }
    pub fn volatilities(&self) -> [T; 3] {
        self.vols
    }
    /// Three-Greek price-space replication of a vanilla smile, per unit foreign
    /// in domestic currency. A VV extrapolation outside elementary price bounds is an error.
    pub fn vanilla_price(&self, k: T, side: FxOptionSide) -> Result<T, FxDeltaError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !positive(k) {
                return Err(FxDeltaError::InvalidInput);
            }
            let total = vv_premium(
                self.forward,
                self.domestic_df,
                T::from_f64(self.expiry),
                self.strikes,
                self.vols,
                k,
                side == FxOptionSide::Call,
            );
            let intrinsic = (self.forward - k) * side.sign() * self.domestic_df;
            let cap = if side == FxOptionSide::Call {
                self.forward
            } else {
                k
            } * self.domestic_df;
            let floor = intrinsic.max_val(T::zero());
            let slack = 64. * f64::EPSILON * cap.val();
            if !total.all_lanes_finite()
                || total.val() + slack < floor.val()
                || total.val() > cap.val() + slack
            {
                Err(FxDeltaError::Numerical)
            } else {
                Ok(total.max_val(floor).min_val(cap))
            }
        })
    }
}

// Log-strike Lagrange basis in Castagna and Mercurio (2007), Eq. 11.
pub(crate) fn vv_weight<T: Real>(k: T, ki: T, kj: T, kl: T) -> T {
    log_ratio(k, kj) / log_ratio(ki, kj) * log_ratio(k, kl) / log_ratio(ki, kl)
}

// Price-space replication (Eq. 7) for both live and fixed expiries.
pub(crate) fn vv_premium<T: Real>(
    forward: T,
    domestic_df: T,
    t: T,
    strikes: [T; 3],
    vols: [T; 3],
    k: T,
    is_call: bool,
) -> T {
    let atm = vols[1];
    let s = atm * t.sqrt();
    let price = |k: T, v, call| black76_price(forward, k, v, t, domestic_df, call);
    // Coincident primal values may carry different quote sensitivities.
    if let Some(i) = strikes.iter().position(|ki| k.same_value_and_risk(ki)) {
        return price(k, vols[i], is_call);
    }
    let d1 = |k: T| log_ratio(forward, k) / s + s * 0.5;
    let dk = d1(k);
    let mut total = price(k, atm, is_call);
    for i in [0, 2] {
        if vols[i].same_value_and_risk(&atm) {
            continue;
        }
        let (j, l) = ((i + 1) % 3, (i + 2) % 3);
        let ki = strikes[i];
        let di = d1(ki);
        let weight = vv_weight(k, ki, strikes[j], strikes[l]);
        if vols[i].val() == atm.val() && !T::has_nested_derivatives() {
            // At zero vol spread the second-order jet is exact. Cancel
            // the pillar vega before either it or its reciprocal overflows.
            let spread = vols[i] - atm;
            let vega = ql_vol::black76_greeks(forward, k, atm, t, domestic_df, is_call).3;
            let relative_volga = di * (di - s) / atm;
            total += weight * vega * spread * (T::one() + relative_volga * spread * 0.5);
            continue;
        }
        // The smile premium over the baseline is identical for call and put.
        let call = ki.val() >= forward.val();
        let log_ratio_vega = (di - dk) * (di + dk) * 0.5;
        if di.val().abs() >= 37. {
            // The OTM premium is DF F phi(d1) times a Mills difference.
            // Combine its density with the hedge ratio before exponentiating.
            let log_fk = log_ratio(forward, ki);
            let log_cash =
                forward.ln() + domestic_df.ln() - dk * dk * 0.5 - 0.5 * std::f64::consts::TAU.ln();
            let weighted = |width| weighted_otm_premium(log_fk, width, di, log_cash);
            total += weight * (weighted(vols[i] * t.sqrt()) - weighted(s));
        } else {
            total +=
                weight * log_ratio_vega.exp() * (price(ki, vols[i], call) - price(ki, atm, call));
        }
    }
    total
}

// Combine the pillar density with the ratio of target to pillar vega.
fn weighted_otm_premium<T: Real>(log_fk: T, width: T, pillar_d1: T, log_cash: T) -> T {
    if width.val() == 0. {
        return T::zero();
    }
    let d = log_fk / width + width * 0.5;
    let z = if log_fk.val() <= 0. { -d } else { d - width };
    let mut drop = ql_math::normal_mills_ratio_ad(z) - ql_math::normal_mills_ratio_ad(z + width);
    if z.val() >= 0. {
        let exact = ql_math::scaled_normal_mills_drop(z.val(), width.val());
        drop = T::from_f64(exact.to_f64()) + (drop - drop.val());
    }
    let log_weight = log_cash + (pillar_d1 - d) * (pillar_d1 + d) * 0.5;
    (log_weight + drop.ln()).exp()
}
