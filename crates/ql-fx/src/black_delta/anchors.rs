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
            let t = T::from_f64(self.expiry);
            let atm = self.vols[1];
            let s = atm * self.expiry.sqrt();
            let price =
                |k: T, v, call| black76_price(self.forward, k, v, t, self.domestic_df, call);
            let d1 = |k: T| log_ratio(self.forward, k) / s + s * 0.5;
            let dk = d1(k);
            let mut total = price(k, atm, side == FxOptionSide::Call);
            for i in [0, 2] {
                let (j, l) = ((i + 1) % 3, (i + 2) % 3);
                let ki = self.strikes[i];
                let di = d1(ki);
                let weight = log_ratio(k, self.strikes[j]) / log_ratio(ki, self.strikes[j])
                    * log_ratio(k, self.strikes[l])
                    / log_ratio(ki, self.strikes[l]);
                let ratio = ((di - dk) * (di + dk) * 0.5).exp();
                // The smile premium over the baseline is identical for call and put.
                let call = ki.val() >= self.forward.val();
                total += weight * ratio * (price(ki, self.vols[i], call) - price(ki, atm, call));
            }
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
