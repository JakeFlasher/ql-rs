//! Dated SV-JY market bridges (seasonality, CPI lag, ZCIIS, YoY cap/floor, floored linkers)
//! and equilibrated Levenberg–Marquardt + SVD-guarded [`IftSystemSensitivity`] smile calibration.

use super::{
    SvJyFourierConfig, SvJyInflationError, SvJyModel, SvJyResult, SvJyRiccatiConfig, all_finite,
    ensure, pos_finite, price_ratio_option_fourier_inner,
};
use crate::cpi_vol_surface::{CpiVolSurfaceError, project_cpi_month_with_seasonality};
use crate::{
    CpiCouponBase, CpiObservation, DatedCpiCouponError, DatedCpiError, DatedFlooredInflationBond,
    DatedFlooredInflationBondValue, DatedMultiplicativeSeasonality, DatedYoyCapFloor,
    DatedYoyCapFloorError, DatedYoyCapFloorValue, DatedYoyError, DatedYoyOptionletValue,
    DatedYoyStrike, DatedZciis, DatedZciisValue, Jy3fMarket, MonthlyCpiHistory, MonthlyCpiIndex,
    MonthlyZeroCurve, YoyHistory, cpi_month_offset, cpi_month_start, observation_is_fixed,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::{CashflowDiscount, YieldTermStructure};
use ql_time::Date;

// ============================================================================
// Dated Market Bridges (Seasonality, Lag, ZCIIS, YoY Cap/Floor, Floored Linker)
// ============================================================================

pub(crate) fn project_cpi_svjy<T: Real>(
    zc: &MonthlyZeroCurve<T>,
    seas: Option<&DatedMultiplicativeSeasonality>,
    month: Date,
) -> SvJyResult<T> {
    project_cpi_month_with_seasonality(zc, seas, month).map_err(|e| match e {
        CpiVolSurfaceError::ZeroCurve(z) => SvJyInflationError::ZeroCurve(z),
        CpiVolSurfaceError::Seasonality(s) => SvJyInflationError::Seasonality(s),
        _ => SvJyInflationError::InvalidParameters("CPI projection failed"),
    })
}

impl<T: Real> SvJyModel<T> {
    /// Month-by-month payment-measure expectation $\mathbb{E}_0^{\mathbb{Q}_n^{T_{\mathrm{pay}}}}[I^{\mathrm{obs}}]$.
    #[allow(clippy::too_many_arguments)]
    fn eval_obs_pay<D: YieldTermStructure<T> + ?Sized>(
        &self,
        obs: CpiObservation,
        idx: &MonthlyCpiIndex,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        lag: i32,
        pay_d: Date,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<T> {
        let t_pay = self.yf(pay_d);
        ensure(
            t_pay.is_finite() && t_pay >= 0.0,
            SvJyInflationError::InvalidDates,
        )?;
        let eval_m = |m: Date| -> SvJyResult<T> {
            if let Some(h) = idx.historical_level(m, market.as_of, history)? {
                return Ok(T::from_f64(h));
            }
            let i0 = project_cpi_svjy(market.zero_curve, market.seasonality, m)?;
            let tm = self.month_sim_time(m, idx, market.as_of, history, lag, pay_d)?;
            self.adjusted_forward_ratio(0.0, tm, t_pay.max(tm), i0, cfg)
        };
        let a = eval_m(obs.first_month())?;
        Ok(match obs.second_month() {
            None => a,
            Some((m2, w)) => (eval_m(m2)? - a).mul_add(T::from_f64(w), a),
        })
    }

    /// Spot-base CPI ratio option on a possibly linearly interpolated observation, with exact
    /// month-by-month forward ratio, shifted strike on `fix1 ^ fix2` straddles, and exact
    /// `f_adj == f_ratio` anchoring when both months are unfixed.
    #[allow(clippy::too_many_arguments)]
    fn price_spot_obs_svjy<D: YieldTermStructure<T> + ?Sized>(
        &self,
        end_obs: CpiObservation,
        idx: &MonthlyCpiIndex,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        lag: i32,
        pay_d: Date,
        base_cpi: T,
        strike_ratio: T,
        is_call: bool,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<(T, T)> {
        let t_pay = self.yf(pay_d);
        ensure(
            t_pay.is_finite() && t_pay >= 0.0,
            SvJyInflationError::InvalidDates,
        )?;
        let eval_m = |m: Date| -> SvJyResult<(T, T, f64, bool)> {
            if let Some(h) = idx.historical_level(m, market.as_of, history)? {
                let v = T::from_f64(h);
                return Ok((v, v, 0.0, true));
            }
            let i0 = project_cpi_svjy(market.zero_curve, market.seasonality, m)?;
            let tm = self.month_sim_time(m, idx, market.as_of, history, lag, pay_d)?;
            if tm <= 0.0 {
                Ok((i0, i0, 0.0, true))
            } else {
                let fwd = self.adjusted_forward_ratio(0.0, tm, t_pay.max(tm), i0, cfg.riccati)?;
                Ok((i0, fwd, tm, false))
            }
        };

        let (raw1, fwd1, t1, fix1) = eval_m(end_obs.first_month())?;
        let Some((m2, w)) = end_obs.second_month() else {
            let f_ratio = fwd1 / base_cpi;
            if fix1 {
                let diff = if is_call {
                    f_ratio - strike_ratio
                } else {
                    strike_ratio - f_ratio
                };
                return Ok((f_ratio, diff.max_val(T::zero())));
            }
            return price_ratio_option_fourier_inner(
                self,
                t1,
                0.0,
                t1,
                t_pay.max(t1),
                raw1 / base_cpi,
                strike_ratio,
                is_call,
                cfg,
            );
        };

        let (raw2, fwd2, t2, fix2) = eval_m(m2)?;
        let fwd_end = (fwd2 - fwd1).mul_add(T::from_f64(w), fwd1);
        let f_ratio = fwd_end / base_cpi;
        if fix1 && fix2 {
            let diff = if is_call {
                f_ratio - strike_ratio
            } else {
                strike_ratio - f_ratio
            };
            return Ok((f_ratio, diff.max_val(T::zero())));
        }
        if fix1 ^ fix2 {
            let (fixed_p, stoch_raw, t_act) = if fix1 {
                ((fwd1 * (1.0 - w)) / base_cpi, (raw2 * w) / base_cpi, t2)
            } else {
                ((fwd2 * w) / base_cpi, (raw1 * (1.0 - w)) / base_cpi, t1)
            };
            let (_, opt) = price_ratio_option_fourier_inner(
                self,
                t_act,
                0.0,
                t_act,
                t_pay.max(t_act),
                stoch_raw,
                strike_ratio - fixed_p,
                is_call,
                cfg,
            )?;
            return Ok((f_ratio, opt));
        }

        let te = (1.0 - w) * t1 + w * t2;
        let conv_m = self.adjusted_forward_ratio(0.0, te, t_pay.max(te), T::one(), cfg.riccati)?;
        let ref_ratio_eff = f_ratio / conv_m;
        let (_, opt) = price_ratio_option_fourier_inner(
            self,
            te,
            0.0,
            te,
            t_pay.max(te),
            ref_ratio_eff,
            strike_ratio,
            is_call,
            cfg,
        )?;
        Ok((f_ratio, opt))
    }

    /// Price a dated [`DatedZciis`] under the SV-JY model (including payment-lag and
    /// forward-start convexity, seasonality, and CPI lag).
    pub fn price_dated_zciis<D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedZciis,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        fixed_rate: T,
        cfg: SvJyRiccatiConfig,
    ) -> SvJyResult<DatedZciisValue<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                market.as_of == self.params.reference_date
                    && market.zero_curve.terms().reference_date == market.as_of
                    && market
                        .dates
                        .valid(market.as_of, market.discount.reference_date()),
                SvJyInflationError::InvalidDates,
            )?;
            let lag = self.curve_lag_months(market.zero_curve)?;
            let pay_d = swap.inflation_payment();
            let t_pay = self.yf(pay_d);
            ensure(t_pay.is_finite(), SvJyInflationError::InvalidDates)?;
            let forecast = |m: Date| project_cpi_svjy(market.zero_curve, market.seasonality, m);

            swap.price_with_inflation_ratio(
                market.as_of,
                market.discount,
                market.discount_clock,
                market.dates,
                fixed_rate,
                || {
                    ensure(t_pay >= 0.0, SvJyInflationError::InvalidDates)?;
                    let start_cpi = self.eval_obs_pay(
                        swap.start_observation(),
                        swap.index(),
                        history,
                        market,
                        lag,
                        pay_d,
                        cfg,
                    )?;
                    let end_cpi = self.eval_obs_pay(
                        swap.end_observation(),
                        swap.index(),
                        history,
                        market,
                        lag,
                        pay_d,
                        cfg,
                    )?;
                    let ratio = if observation_is_fixed(
                        swap.start_observation(),
                        swap.index(),
                        market.as_of,
                        history,
                    )? {
                        end_cpi / start_cpi
                    } else {
                        let s_raw = swap.start_observation().level(
                            swap.index(),
                            market.as_of,
                            history,
                            &forecast,
                        )?;
                        let e_raw = swap.end_observation().level(
                            swap.index(),
                            market.as_of,
                            history,
                            &forecast,
                        )?;
                        let ts = self.obs_sim_time(
                            swap.start_observation(),
                            swap.index(),
                            market.as_of,
                            history,
                            lag,
                            pay_d,
                        )?;
                        let te = self.obs_sim_time(
                            swap.end_observation(),
                            swap.index(),
                            market.as_of,
                            history,
                            lag,
                            pay_d,
                        )?;
                        self.adjusted_forward_ratio(
                            ts.min(te),
                            te,
                            t_pay.max(te),
                            e_raw / s_raw,
                            cfg,
                        )?
                    };
                    Ok((start_cpi, end_cpi, ratio))
                },
            )
        })
    }

    /// Price a dated [`DatedYoyCapFloor`] under SV-JY using exact Riccati COS or Lewis optionlets.
    pub fn price_dated_yoy_capfloor<D: YieldTermStructure<T> + ?Sized>(
        &self,
        capfloor: &DatedYoyCapFloor<T>,
        history: YoyHistory<'_>,
        market: &Jy3fMarket<'_, T, D>,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<DatedYoyCapFloorValue<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                market.as_of == self.params.reference_date
                    && market.zero_curve.terms().reference_date == market.as_of
                    && market
                        .dates
                        .valid(market.as_of, market.discount.reference_date()),
                SvJyInflationError::InvalidDates,
            )?;
            if !capfloor.index().accepts(history) {
                return Err(DatedYoyCapFloorError::InvalidTerms.into());
            }
            let lag = self.curve_lag_months(market.zero_curve)?;
            let disc = CashflowDiscount::new(
                market.discount,
                market.discount_clock,
                market.dates.npv_date,
            )?;
            let cpi_h = match history {
                YoyHistory::Ratio(h) => Some(h),
                YoyHistory::Quoted(_) => None,
            };
            let idx = history.index();
            let mut optionlet_vals = Vec::with_capacity(capfloor.optionlets().len());
            let (mut yoy_annuity, mut weighted_fwd) = (T::zero(), T::zero());

            for opt in capfloor.optionlets() {
                if !market.dates.entitled(opt.payment_date) {
                    optionlet_vals.push(DatedYoyOptionletValue {
                        forward: None,
                        is_fixed: false,
                        expiry: 0.0,
                        npv: T::zero(),
                    });
                    continue;
                }
                let df = disc.at(opt.payment_date)?;
                let t_pay = self.yf(opt.payment_date);
                ensure(
                    t_pay.is_finite() && t_pay >= 0.0,
                    SvJyInflationError::InvalidDates,
                )?;
                let resolve_m = |m: Date| -> SvJyResult<(T, f64)> {
                    if let Some(h) = cpi_h
                        && let Some(v) = idx.historical_level(m, market.as_of, h)?
                    {
                        return Ok((T::from_f64(v), 0.0));
                    }
                    let tm = self
                        .yf(cpi_month_offset(m, lag)?.min(opt.payment_date))
                        .max(0.0)
                        .min(t_pay);
                    ensure(tm.is_finite(), SvJyInflationError::InvalidDates)?;
                    let lvl = project_cpi_svjy(market.zero_curve, market.seasonality, m)?;
                    Ok((lvl, tm))
                };
                let month_yoy_svjy = |m_curr: Date| -> SvJyResult<(T, T, f64, f64, bool)> {
                    let m_curr = cpi_month_start(m_curr)?;
                    let m_prev = cpi_month_offset(m_curr, -12)?;
                    if cpi_h.is_none() && m_prev < market.zero_curve.terms().base_month {
                        return Err(DatedYoyError::MissingCpiProjection(m_prev).into());
                    }
                    let ((i1, t1), (i2, t2)) = (resolve_m(m_prev)?, resolve_m(m_curr)?);
                    let raw = i2 / i1;
                    if t2 <= 0.0 {
                        Ok((raw, raw, 0.0, 0.0, true))
                    } else {
                        let t1_e = t1.min(t2);
                        let adj =
                            self.adjusted_forward_ratio(t1_e, t2, t_pay.max(t2), raw, cfg.riccati)?;
                        Ok((raw, adj, t1_e, t2, false))
                    }
                };
                let resolve_yoy_month = |m_curr: Date| -> SvJyResult<(T, T, f64, f64, bool)> {
                    match history {
                        YoyHistory::Quoted(qh) => {
                            if let Some(r) = qh.historical_rate(m_curr, market.as_of)? {
                                let ratio = T::one() + r;
                                return Ok((ratio, ratio, 0.0, 0.0, true));
                            }
                            month_yoy_svjy(m_curr)
                        }
                        YoyHistory::Ratio(ch) => {
                            if let Some(a) = idx.historical_level(m_curr, market.as_of, ch)? {
                                let prior = cpi_month_offset(m_curr, -12)?;
                                let b = idx.historical_level(prior, market.as_of, ch)?.ok_or(
                                    DatedYoyError::Cpi(DatedCpiError::MissingFixing(prior)),
                                )?;
                                let ratio = T::from_f64(a / b);
                                return Ok((ratio, ratio, 0.0, 0.0, true));
                            }
                            month_yoy_svjy(m_curr)
                        }
                    }
                };

                let used_forecast = std::cell::Cell::new(false);
                let used_cpi_level_interp = std::cell::Cell::new(false);
                let fwd_rate = opt.observation.rate_with_cpi_forecast(
                    market.as_of,
                    history,
                    |m| {
                        used_forecast.set(true);
                        Ok::<T, SvJyInflationError>(month_yoy_svjy(m)?.1 - T::one())
                    },
                    |m| {
                        used_forecast.set(true);
                        used_cpi_level_interp.set(true);
                        match cpi_h {
                            Some(h) => {
                                let i0 =
                                    project_cpi_svjy(market.zero_curve, market.seasonality, m)?;
                                let tm = self.month_sim_time(
                                    m,
                                    idx,
                                    market.as_of,
                                    h,
                                    lag,
                                    opt.payment_date,
                                )?;
                                self.adjusted_forward_ratio(0.0, tm, t_pay.max(tm), i0, cfg.riccati)
                            }
                            None => project_cpi_svjy(market.zero_curve, market.seasonality, m),
                        }
                    },
                )?;
                let is_fixed = !used_forecast.get();

                enum YoyPricingSpec<U> {
                    Intrinsic,
                    Single {
                        t1: f64,
                        t2: f64,
                        ref_ratio: U,
                        fixed_part: U,
                        stoch_weight: f64,
                    },
                }

                let (expiry, spec) = if is_fixed {
                    (0.0, YoyPricingSpec::Intrinsic)
                } else {
                    let m1 = cpi_month_start(opt.observation.first_month())?;
                    let (raw1, adj1, t1a, t1b, fix1) = resolve_yoy_month(m1)?;
                    match cpi_month_offset(m1, 1)
                        .ok()
                        .filter(|&m2| opt.observation.latest_month() == m2)
                    {
                        None => {
                            if fix1 {
                                (0.0, YoyPricingSpec::Intrinsic)
                            } else {
                                (
                                    t1b,
                                    YoyPricingSpec::Single {
                                        t1: t1a,
                                        t2: t1b,
                                        ref_ratio: raw1,
                                        fixed_part: T::zero(),
                                        stoch_weight: 1.0,
                                    },
                                )
                            }
                        }
                        Some(m2) => {
                            let (y_c, mo_c, day_c) = opt.observation.contract_date().ymd();
                            let w = f64::from(day_c.saturating_sub(1))
                                / f64::from(ql_time::days_in_month(y_c, mo_c));
                            let (raw2, adj2, t2a, t2b, fix2) = resolve_yoy_month(m2)?;
                            let t2_m = (1.0 - w) * t1b + w * t2b;
                            if fix1 && fix2 {
                                (0.0, YoyPricingSpec::Intrinsic)
                            } else if fix1 ^ fix2 {
                                if used_cpi_level_interp.get() {
                                    // Historical contract month straddle (e.g. lag = 0 at boundary):
                                    // rate = ((1 - w) I(m1) + w I(m2)) / I_prior - 1.
                                    let prev_days = ql_time::days_in_month(y_c - 1, mo_c);
                                    let w_prev = f64::from(day_c.min(prev_days).saturating_sub(1))
                                        / f64::from(prev_days);
                                    let b1 = resolve_m(cpi_month_offset(m1, -12)?)?.0;
                                    let b2 = resolve_m(cpi_month_offset(m2, -12)?)?.0;
                                    let b_lvl = (b2 - b1).mul_add(T::from_f64(w_prev), b1);
                                    let (i1_c, _) = resolve_m(m1)?;
                                    let (i2_c, _) = resolve_m(m2)?;
                                    let (fixed_part, ref_ratio, stoch_weight, t_act) = if fix1 {
                                        (i1_c * (1.0 - w) / b_lvl, i2_c / b_lvl, w, t2b)
                                    } else {
                                        (i2_c * w / b_lvl, i1_c / b_lvl, 1.0 - w, t1b)
                                    };
                                    (
                                        t2_m,
                                        YoyPricingSpec::Single {
                                            t1: 0.0,
                                            t2: t_act,
                                            ref_ratio,
                                            fixed_part,
                                            stoch_weight,
                                        },
                                    )
                                } else if fix1 {
                                    (
                                        t2_m,
                                        YoyPricingSpec::Single {
                                            t1: t2a,
                                            t2: t2b,
                                            ref_ratio: raw2,
                                            fixed_part: adj1 * (1.0 - w),
                                            stoch_weight: w,
                                        },
                                    )
                                } else {
                                    (
                                        t2_m,
                                        YoyPricingSpec::Single {
                                            t1: t1a,
                                            t2: t1b,
                                            ref_ratio: raw1,
                                            fixed_part: adj2 * w,
                                            stoch_weight: 1.0 - w,
                                        },
                                    )
                                }
                            } else {
                                let t1_m = ((1.0 - w) * t1a + w * t2a).min(t2_m);
                                let conv_m = self.adjusted_forward_ratio(
                                    t1_m,
                                    t2_m,
                                    t_pay.max(t2_m),
                                    T::one(),
                                    cfg.riccati,
                                )?;
                                let ref_ratio_eff = (T::one() + fwd_rate) / conv_m;
                                (
                                    t2_m,
                                    YoyPricingSpec::Single {
                                        t1: t1_m,
                                        t2: t2_m,
                                        ref_ratio: ref_ratio_eff,
                                        fixed_part: T::zero(),
                                        stoch_weight: 1.0,
                                    },
                                )
                            }
                        }
                    }
                };

                let ann_i = df * (opt.notional * opt.accrual_fraction);
                yoy_annuity += ann_i;
                weighted_fwd += ann_i * fwd_rate;
                let price_side = |strike: T, is_cap: bool| -> SvJyResult<T> {
                    match spec {
                        YoyPricingSpec::Intrinsic => {
                            let cpn = opt.gearing.mul_add(fwd_rate, opt.spread);
                            let raw = if is_cap { cpn - strike } else { strike - cpn };
                            Ok(ann_i * raw.max_val(T::zero()))
                        }
                        YoyPricingSpec::Single {
                            t1,
                            t2,
                            ref_ratio,
                            fixed_part,
                            stoch_weight,
                        } => {
                            let k_eff = (strike - opt.spread) / opt.gearing;
                            let is_call = is_cap == (opt.gearing.val() > 0.0);
                            let k_shift = ((T::one() + k_eff) - fixed_part) / stoch_weight;
                            let (_, undisc) = price_ratio_option_fourier_inner(
                                self,
                                t2,
                                t1,
                                t2,
                                t_pay.max(t2),
                                ref_ratio,
                                k_shift,
                                is_call,
                                cfg,
                            )?;
                            Ok(ann_i * opt.gearing.abs() * (undisc * stoch_weight))
                        }
                    }
                };
                let net = match opt.strikes {
                    DatedYoyStrike::Cap(k) => price_side(k, true)?,
                    DatedYoyStrike::Floor(k) => price_side(k, false)?,
                    DatedYoyStrike::Collar { cap, floor } => {
                        price_side(cap, true)? - price_side(floor, false)?
                    }
                };
                optionlet_vals.push(DatedYoyOptionletValue {
                    forward: Some(fwd_rate),
                    is_fixed,
                    expiry,
                    npv: net,
                });
            }
            let npv = optionlet_vals.iter().fold(T::zero(), |acc, v| acc + v.npv);
            let atm_yoy_swap_rate = (yoy_annuity.val() > 0.0).then(|| weighted_fwd / yoy_annuity);
            Ok(DatedYoyCapFloorValue {
                npv,
                yoy_annuity,
                atm_yoy_swap_rate,
                optionlets: optionlet_vals,
            })
        })
    }

    /// Price a dated [`DatedFlooredInflationBond`] (TIPS / OATi) under SV-JY, preserving exact
    /// decomposition `floored_bond_npv == vanilla_bond_npv + deflation_floor_npv`.
    pub fn price_dated_floored_inflation_bond<D: YieldTermStructure<T> + ?Sized>(
        &self,
        bond: &DatedFlooredInflationBond<T>,
        history: &MonthlyCpiHistory,
        market: &Jy3fMarket<'_, T, D>,
        cfg: SvJyFourierConfig,
    ) -> SvJyResult<DatedFlooredInflationBondValue<T>> {
        TapeScope::rollback_on_err(|| {
            ensure(
                market.as_of == self.params.reference_date
                    && market.zero_curve.terms().reference_date == market.as_of
                    && market
                        .dates
                        .valid(market.as_of, market.discount.reference_date()),
                SvJyInflationError::InvalidDates,
            )?;
            let lag = self.curve_lag_months(market.zero_curve)?;
            let disc = CashflowDiscount::new(
                market.discount,
                market.discount_clock,
                market.dates.npv_date,
            )?;
            let idx = bond.leg().index();
            let forecast = |m: Date| project_cpi_svjy(market.zero_curve, market.seasonality, m);

            let resolve_obs_and_time = |obs: CpiObservation, pay: Date| -> SvJyResult<(T, f64)> {
                let lvl = obs.level(idx, market.as_of, history, &forecast)?;
                let t = self.obs_sim_time(obs, idx, market.as_of, history, lag, pay)?;
                Ok((lvl, t))
            };

            let eval_expected_ratio = |base: CpiCouponBase<T>,
                                       start_obs: Option<CpiObservation>,
                                       end_obs: CpiObservation,
                                       pay: Date|
             -> SvJyResult<T> {
                let s_fixed = match (base, start_obs) {
                    (CpiCouponBase::FixedBase(_), _) => true,
                    (_, Some(so)) => observation_is_fixed(so, idx, market.as_of, history)?,
                    _ => {
                        return Err(SvJyInflationError::InvalidParameters(
                            "missing start observation on floored inflation bond",
                        ));
                    }
                };
                if s_fixed {
                    let base_cpi = match (base, start_obs) {
                        (CpiCouponBase::FixedBase(b), _) => b,
                        (_, Some(so)) => so.level(idx, market.as_of, history, &forecast)?,
                        _ => unreachable!(),
                    };
                    let end_cpi =
                        self.eval_obs_pay(end_obs, idx, history, market, lag, pay, cfg.riccati)?;
                    return Ok(end_cpi / base_cpi);
                }
                let so = start_obs.unwrap();
                let t_pay = self.yf(pay);
                ensure(
                    t_pay.is_finite() && t_pay >= 0.0,
                    SvJyInflationError::InvalidDates,
                )?;
                let (s_raw, ts) = resolve_obs_and_time(so, pay)?;
                let (e_raw, te) = resolve_obs_and_time(end_obs, pay)?;
                self.adjusted_forward_ratio(
                    ts.min(te),
                    te,
                    t_pay.max(te),
                    e_raw / s_raw,
                    cfg.riccati,
                )
            };

            let coupons = bond.leg().coupons();
            let mut overrides = Vec::with_capacity(coupons.len());
            let mut base_levels = Vec::with_capacity(coupons.len());
            for c in coupons {
                let u = c.underlying();
                if !u.entitled_at(market.dates) {
                    overrides.push(None);
                    base_levels.push(T::one());
                    continue;
                }
                let base_lvl = match (u.base(), u.start_observation()) {
                    (CpiCouponBase::FixedBase(b), _) => b,
                    (_, Some(so)) => so.level(idx, market.as_of, history, &forecast)?,
                    _ => {
                        return Err(SvJyInflationError::InvalidParameters(
                            "missing start observation on floored inflation bond",
                        ));
                    }
                };
                base_levels.push(base_lvl);
                if c.is_capped() || c.is_floored() {
                    overrides.push(None);
                } else {
                    overrides.push(Some(eval_expected_ratio(
                        u.base(),
                        u.start_observation(),
                        u.end_observation(),
                        u.payment_date(),
                    )?));
                }
            }
            let principal_override =
                match bond.leg().principal_flow() {
                    Some(pf) if market.dates.entitled(pf.payment_date) => Some(
                        eval_expected_ratio(pf.base, pf.start_obs, pf.end_obs, pf.payment_date)?,
                    ),
                    _ => None,
                };

            let leg_val = bond.leg().price_each_with_overrides(
                market.as_of,
                history,
                market.discount,
                market.discount_clock,
                market.dates,
                |i| SvJyLegCouponPricer {
                    model: self,
                    idx,
                    history,
                    market,
                    lag,
                    start_obs: coupons[i].underlying().start_observation(),
                    end_obs: coupons[i].underlying().end_observation(),
                    base_cpi: base_levels[i],
                    payment_date: coupons[i].underlying().payment_date(),
                    cfg,
                },
                |i| Ok(overrides[i]),
                principal_override,
                |m| forecast(m).map_err(|_| DatedCpiCouponError::InvalidValue),
            )?;

            let f = bond.principal_floor();
            let (deflation_floor_npv, principal_floor_option_rate) =
                if !market.dates.entitled(f.payment_date) {
                    (T::zero(), T::zero())
                } else {
                    let df = disc.at(f.payment_date)?;
                    let t_pay = self.yf(f.payment_date);
                    ensure(
                        t_pay.is_finite() && t_pay >= 0.0,
                        SvJyInflationError::InvalidDates,
                    )?;
                    let end_obs =
                        CpiObservation::resolve(f.maturity_date, f.lag_months, f.interpolation)?;
                    let start_obs = match f.base {
                        CpiCouponBase::FixedBase(_) => None,
                        CpiCouponBase::ContractBaseDate(d) => {
                            Some(CpiObservation::resolve(d, f.lag_months, f.interpolation)?)
                        }
                        CpiCouponBase::PeriodReset => Some(CpiObservation::resolve(
                            f.start_date,
                            f.lag_months,
                            f.interpolation,
                        )?),
                        CpiCouponBase::FixingBaseDate(d) => {
                            Some(CpiObservation::resolve(d, 0, f.interpolation)?)
                        }
                    };
                    let s_fixed = match (f.base, start_obs) {
                        (CpiCouponBase::FixedBase(_), _) => true,
                        (_, Some(so)) => observation_is_fixed(so, idx, market.as_of, history)?,
                        _ => unreachable!(),
                    };
                    let (_, undisc) = if s_fixed {
                        let base_cpi = match (f.base, start_obs) {
                            (CpiCouponBase::FixedBase(b), _) => b,
                            (_, Some(so)) => so.level(idx, market.as_of, history, &forecast)?,
                            _ => unreachable!(),
                        };
                        self.price_spot_obs_svjy(
                            end_obs,
                            idx,
                            history,
                            market,
                            lag,
                            f.payment_date,
                            base_cpi,
                            f.floor_ratio,
                            false,
                            cfg,
                        )?
                    } else {
                        let so = start_obs.unwrap();
                        let (e_raw, te) = resolve_obs_and_time(end_obs, f.payment_date)?;
                        let (s_raw, ts) = resolve_obs_and_time(so, f.payment_date)?;
                        price_ratio_option_fourier_inner(
                            self,
                            te,
                            ts.min(te),
                            te,
                            t_pay.max(te),
                            e_raw / s_raw,
                            f.floor_ratio,
                            false,
                            cfg,
                        )?
                    };
                    (f.notional * df * undisc, undisc)
                };
            let vanilla_bond_npv = leg_val.npv;
            let floored_bond_npv = vanilla_bond_npv + deflation_floor_npv;
            Ok(DatedFlooredInflationBondValue {
                coupon_npv: leg_val.coupon_npv,
                vanilla_principal_npv: leg_val.principal_npv,
                vanilla_bond_npv,
                deflation_floor_npv,
                floored_bond_npv,
                principal_floor_option_rate,
                leg_value: leg_val,
            })
        })
    }
}

struct SvJyLegCouponPricer<'a, T: Real, D: YieldTermStructure<T> + ?Sized> {
    model: &'a SvJyModel<T>,
    idx: &'a MonthlyCpiIndex,
    history: &'a MonthlyCpiHistory,
    market: &'a Jy3fMarket<'a, T, D>,
    lag: i32,
    start_obs: Option<CpiObservation>,
    end_obs: CpiObservation,
    base_cpi: T,
    payment_date: Date,
    cfg: SvJyFourierConfig,
}

impl<T: Real, D: YieldTermStructure<T> + ?Sized> crate::CpiCouponPricer<T>
    for SvJyLegCouponPricer<'_, T, D>
{
    fn price_ratio_option(
        &self,
        regime: crate::ForwardCpiLifecycleRegime,
        raw_forward_ratio: T,
        ratio_strike: T,
        is_call: bool,
        _vol_start_date: Option<Date>,
        _vol_end_date: Date,
    ) -> Result<(T, T, T), DatedCpiCouponError> {
        TapeScope::rollback_on_err(|| {
            if !pos_finite(raw_forward_ratio) || !ratio_strike.all_lanes_finite() {
                return Err(DatedCpiCouponError::InvalidTerms);
            }
            match regime {
                crate::ForwardCpiLifecycleRegime::Historical => {
                    let diff = if is_call {
                        raw_forward_ratio - ratio_strike
                    } else {
                        ratio_strike - raw_forward_ratio
                    };
                    Ok((raw_forward_ratio, diff.max_val(T::zero()), T::zero()))
                }
                crate::ForwardCpiLifecycleRegime::SpotBase => {
                    let (adj, opt) = self
                        .model
                        .price_spot_obs_svjy(
                            self.end_obs,
                            self.idx,
                            self.history,
                            self.market,
                            self.lag,
                            self.payment_date,
                            self.base_cpi,
                            ratio_strike,
                            is_call,
                            self.cfg,
                        )
                        .map_err(|_| DatedCpiCouponError::InvalidValue)?;
                    Ok((adj, opt, T::zero()))
                }
                crate::ForwardCpiLifecycleRegime::ForwardStarting => {
                    let te = self
                        .model
                        .obs_sim_time(
                            self.end_obs,
                            self.idx,
                            self.market.as_of,
                            self.history,
                            self.lag,
                            self.payment_date,
                        )
                        .map_err(|_| DatedCpiCouponError::InvalidDates)?;
                    let so = self.start_obs.ok_or(DatedCpiCouponError::InvalidDates)?;
                    let ts = self
                        .model
                        .obs_sim_time(
                            so,
                            self.idx,
                            self.market.as_of,
                            self.history,
                            self.lag,
                            self.payment_date,
                        )
                        .map_err(|_| DatedCpiCouponError::InvalidDates)?;
                    let t_pay = self.model.yf(self.payment_date);
                    if !t_pay.is_finite() || t_pay < 0.0 {
                        return Err(DatedCpiCouponError::InvalidDates);
                    }
                    let (adj, opt) = price_ratio_option_fourier_inner(
                        self.model,
                        te,
                        ts.min(te),
                        te,
                        t_pay.max(te),
                        raw_forward_ratio,
                        ratio_strike,
                        is_call,
                        self.cfg,
                    )
                    .map_err(|_| DatedCpiCouponError::InvalidValue)?;
                    Ok((adj, opt, T::zero()))
                }
            }
        })
    }
}

// ============================================================================
// Equilibrated LM + SVD-Guarded IFT Multi-Expiry Smile Calibration
// ============================================================================

/// Calibration instrument for joint SV-JY smile calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SvJyCalibrationInstrument<T: Real = f64> {
    /// ZC CPI cap (`is_call = true`) or floor (`is_call = false`) at `(t_obs, t_pay)`.
    ZcCpiOption {
        notional: T,
        discount_factor: T,
        t_obs: f64,
        t_pay: f64,
        forward_cpi_ratio: T,
        strike_ratio: T,
        is_call: bool,
    },
    /// Forward-starting YoY caplet (`is_cap = true`) or floorlet (`is_cap = false`).
    YoyOptionlet {
        notional: T,
        accrual_fraction: f64,
        discount_factor: T,
        t1: f64,
        t2: f64,
        t_pay: f64,
        raw_forward_ratio: T,
        strike_rate: T,
        is_cap: bool,
    },
}

impl<T: Real> SvJyCalibrationInstrument<T> {
    fn map_scalars<U: Real>(&self, mut f: impl FnMut(T) -> U) -> SvJyCalibrationInstrument<U> {
        match *self {
            Self::ZcCpiOption {
                notional,
                discount_factor,
                t_obs,
                t_pay,
                forward_cpi_ratio,
                strike_ratio,
                is_call,
            } => SvJyCalibrationInstrument::ZcCpiOption {
                notional: f(notional),
                discount_factor: f(discount_factor),
                t_obs,
                t_pay,
                forward_cpi_ratio: f(forward_cpi_ratio),
                strike_ratio: f(strike_ratio),
                is_call,
            },
            Self::YoyOptionlet {
                notional,
                accrual_fraction,
                discount_factor,
                t1,
                t2,
                t_pay,
                raw_forward_ratio,
                strike_rate,
                is_cap,
            } => SvJyCalibrationInstrument::YoyOptionlet {
                notional: f(notional),
                accrual_fraction,
                discount_factor: f(discount_factor),
                t1,
                t2,
                t_pay,
                raw_forward_ratio: f(raw_forward_ratio),
                strike_rate: f(strike_rate),
                is_cap,
            },
        }
    }

    fn price(&self, model: &SvJyModel<T>, fourier: SvJyFourierConfig) -> SvJyResult<T> {
        match *self {
            Self::ZcCpiOption {
                notional,
                discount_factor,
                t_obs,
                t_pay,
                forward_cpi_ratio,
                strike_ratio,
                is_call,
            } => Ok(model
                .price_zc_cpi_option(
                    notional,
                    discount_factor,
                    t_obs,
                    t_pay,
                    forward_cpi_ratio,
                    strike_ratio,
                    is_call,
                    fourier,
                )?
                .npv),
            Self::YoyOptionlet {
                notional,
                accrual_fraction,
                discount_factor,
                t1,
                t2,
                t_pay,
                raw_forward_ratio,
                strike_rate,
                is_cap,
            } => Ok(model
                .price_yoy_optionlet(
                    notional,
                    accrual_fraction,
                    discount_factor,
                    t1,
                    t2,
                    t_pay,
                    raw_forward_ratio,
                    strike_rate,
                    is_cap,
                    fourier,
                )?
                .npv),
        }
    }

    fn has_derivative_lanes(&self) -> bool {
        match *self {
            Self::ZcCpiOption {
                notional,
                discount_factor,
                forward_cpi_ratio,
                strike_ratio,
                ..
            } => [notional, discount_factor, forward_cpi_ratio, strike_ratio]
                .iter()
                .any(Real::has_nonzero_derivative_lanes),
            Self::YoyOptionlet {
                notional,
                discount_factor,
                raw_forward_ratio,
                strike_rate,
                ..
            } => [notional, discount_factor, raw_forward_ratio, strike_rate]
                .iter()
                .any(Real::has_nonzero_derivative_lanes),
        }
    }
}

/// Weighted market quote for joint SV-JY smile calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SvJyCalibrationQuote<T: Real = f64> {
    pub instrument: SvJyCalibrationInstrument<T>,
    pub market_price: T,
    pub weight: f64,
}

/// Configuration for equilibrated Levenberg–Marquardt + SVD-guarded IFT calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct SvJyCalibrationConfig {
    /// Indices of piecewise $\sigma_I(t_k)$ pillars to calibrate (empty => all pillars).
    pub sigma_i_indices: Vec<usize>,
    pub calibrate_kappa_v: bool,
    pub calibrate_xi_v: bool,
    pub calibrate_rho_iv: bool,
    pub fourier: SvJyFourierConfig,
    pub tol: f64,
    pub max_iter: usize,
    pub max_condition_number: f64,
}

impl Default for SvJyCalibrationConfig {
    fn default() -> Self {
        Self {
            sigma_i_indices: Vec::new(),
            calibrate_kappa_v: true,
            calibrate_xi_v: true,
            calibrate_rho_iv: true,
            fourier: SvJyFourierConfig::default(),
            tol: 1e-11,
            max_iter: 120,
            max_condition_number: 1e11,
        }
    }
}

/// Result of joint SV-JY smile calibration with exact SVD-guarded [`IftSystemSensitivity`].
#[derive(Clone, Debug)]
pub struct SvJyCalibrationResult<T: Real = f64> {
    pub model: SvJyModel<T>,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub residuals: Vec<T>,
    pub sensitivity: IftSystemSensitivity,
    pub condition_number: f64,
    pub iterations: usize,
}

#[derive(Clone, Copy, Debug)]
enum CalibParamKind {
    SigmaI(usize),
    KappaV,
    XiV,
    RhoIv,
}

struct CalibLayout {
    params: Vec<CalibParamKind>,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl CalibLayout {
    fn dim(&self) -> usize {
        self.params.len()
    }

    fn extract(&self, m: &SvJyModel<f64>) -> Vec<f64> {
        let p = m.params();
        self.params
            .iter()
            .map(|&k| match k {
                CalibParamKind::SigmaI(i) => p.sigma_i.sigmas[i],
                CalibParamKind::KappaV => p.kappa_v,
                CalibParamKind::XiV => p.xi_v,
                CalibParamKind::RhoIv => p.corr.rho_iv,
            })
            .collect()
    }

    fn u_to_phys<U: Real>(&self, u: U, idx: usize) -> U {
        let (lo, hi) = (self.lo[idx], self.hi[idx]);
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        // Smooth tanh map strictly inside (lo, hi).
        let e2 = (u * 2.0).exp();
        let th = if u.val() >= 0.0 {
            let em2 = (-u * 2.0).exp();
            (U::one() - em2) / (U::one() + em2)
        } else {
            (e2 - U::one()) / (e2 + U::one())
        };
        th.mul_add(U::from_f64(half), U::from_f64(mid))
    }

    fn phys_to_u(&self, x: f64, idx: usize) -> f64 {
        let (lo, hi) = (self.lo[idx], self.hi[idx]);
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        let t = ((x - mid) / half).clamp(-0.999_999, 0.999_999);
        0.5 * ((1.0 + t) / (1.0 - t)).ln()
    }

    fn apply_theta<U: Real>(&self, base: &SvJyModel<U>, theta: &[U]) -> SvJyResult<SvJyModel<U>> {
        let mut p = base.params().clone();
        for (&kind, &val) in self.params.iter().zip(theta.iter()) {
            match kind {
                CalibParamKind::SigmaI(i) => p.sigma_i.sigmas[i] = val,
                CalibParamKind::KappaV => p.kappa_v = val,
                CalibParamKind::XiV => p.xi_v = val,
                CalibParamKind::RhoIv => p.corr.rho_iv = val,
            }
        }
        SvJyModel::new(p)
    }

    fn is_interior(&self, theta: &[f64]) -> bool {
        theta.iter().enumerate().all(|(i, &v)| {
            let span = self.hi[i] - self.lo[i];
            let margin = 1e-6 * span;
            v.is_finite() && v > self.lo[i] + margin && v < self.hi[i] - margin
        })
    }
}

fn svd_guarded_inverse(mat: &DMatrix<f64>, max_cond: f64) -> SvJyResult<(DMatrix<f64>, f64)> {
    let n = mat.nrows();
    ensure(
        n == mat.ncols() && n > 0 && mat.iter().all(|v| v.is_finite()),
        SvJyInflationError::SingularJacobian,
    )?;
    let svd = mat.clone().svd(true, true);
    let (Some(u), Some(vt)) = (svd.u, svd.v_t) else {
        return Err(SvJyInflationError::SingularJacobian);
    };
    let s = &svd.singular_values;
    let s_max = s.iter().copied().fold(0.0_f64, f64::max);
    let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
    ensure(
        s_max.is_finite() && s_min.is_finite() && s_max > 1e-30 && s_min > 0.0,
        SvJyInflationError::SingularJacobian,
    )?;
    let cond = s_max / s_min;
    ensure(
        cond.is_finite() && cond <= max_cond,
        SvJyInflationError::SingularJacobian,
    )?;
    let mut inv = DMatrix::<f64>::zeros(n, n);
    for k in 0..n {
        let inv_sk = 1.0 / s[k];
        for i in 0..n {
            for j in 0..n {
                inv[(i, j)] += vt[(k, i)] * inv_sk * u[(j, k)];
            }
        }
    }
    ensure(
        inv.iter().all(|v| v.is_finite()),
        SvJyInflationError::SingularJacobian,
    )?;
    Ok((inv, cond))
}

#[allow(clippy::too_many_arguments)]
fn eval_res_f64(
    base0: &SvJyModel<f64>,
    insts0: &[SvJyCalibrationInstrument<f64>],
    prices0: &[f64],
    weights: &[f64],
    layout: &CalibLayout,
    coords: &[f64],
    use_u_map: bool,
    fourier: SvJyFourierConfig,
) -> SvJyResult<DVector<f64>> {
    let p_dim = layout.dim();
    let m_q = insts0.len();
    let theta: Vec<f64> = (0..p_dim)
        .map(|j| {
            if use_u_map {
                layout.u_to_phys(coords[j], j)
            } else {
                coords[j]
            }
        })
        .collect();
    let model = layout.apply_theta(base0, &theta)?;
    let mut res = DVector::<f64>::zeros(m_q);
    for i in 0..m_q {
        let px = insts0[i].price(&model, fourier)?;
        res[i] = weights[i] * (px - prices0[i]);
    }
    ensure(
        res.iter().all(|v| v.is_finite()),
        SvJyInflationError::NumericalFailure("non-finite calibration residual"),
    )?;
    Ok(res)
}

#[allow(clippy::too_many_arguments)]
fn eval_res_and_jac_dual(
    base_d8: &SvJyModel<Dual<8>>,
    insts_d8: &[SvJyCalibrationInstrument<Dual<8>>],
    prices0: &[f64],
    weights: &[f64],
    layout: &CalibLayout,
    coords: &[f64],
    use_u_map: bool,
    fourier: SvJyFourierConfig,
) -> SvJyResult<(DVector<f64>, DMatrix<f64>)> {
    let p_dim = layout.dim();
    let m_q = insts_d8.len();
    let mut res = DVector::<f64>::zeros(m_q);
    let mut jac = DMatrix::<f64>::zeros(m_q, p_dim);
    let mut block_start = 0;
    while block_start < p_dim {
        let block_len = (p_dim - block_start).min(8);
        let mut theta_d8 = Vec::with_capacity(p_dim);
        for (j, &cj) in coords.iter().enumerate().take(p_dim) {
            let v = if j >= block_start && j < block_start + block_len {
                Dual::<8>::variable(cj, j - block_start)
            } else {
                Dual::<8>::from_value(cj)
            };
            theta_d8.push(if use_u_map { layout.u_to_phys(v, j) } else { v });
        }
        let model_d8 = layout.apply_theta(base_d8, &theta_d8)?;
        for i in 0..m_q {
            let px = insts_d8[i].price(&model_d8, fourier)?;
            if block_start == 0 {
                res[i] = weights[i] * (px.val - prices0[i]);
            }
            for k in 0..block_len {
                jac[(i, block_start + k)] = weights[i] * px.d[k];
            }
        }
        block_start += block_len;
    }
    ensure(
        res.iter().all(|v| v.is_finite()) && jac.iter().all(|v| v.is_finite()),
        SvJyInflationError::NumericalFailure("non-finite calibration Jacobian"),
    )?;
    Ok((res, jac))
}

fn eval_hessian_opt(
    base_d2: &SvJyModel<Dual2<4>>,
    insts_d2: &[SvJyCalibrationInstrument<Dual2<4>>],
    prices0: &[f64],
    weights: &[f64],
    layout: &CalibLayout,
    theta: &[f64],
    fourier: SvJyFourierConfig,
) -> SvJyResult<(DVector<f64>, DMatrix<f64>, DMatrix<f64>)> {
    let p_dim = layout.dim();
    let m_q = insts_d2.len();
    let (res, jac) = eval_res_and_jac_dual(
        &base_d2.map_scalars(|x| Dual::<8>::from_value(x.val())),
        &insts_d2
            .iter()
            .map(|inst| inst.map_scalars(|x| Dual::<8>::from_value(x.val())))
            .collect::<Vec<_>>(),
        prices0,
        weights,
        layout,
        theta,
        false,
        fourier,
    )?;
    let mut h_opt = jac.transpose() * &jac;
    let mkt_norm = prices0
        .iter()
        .zip(weights)
        .map(|(p, w)| (w * p).powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    if res.norm() <= 1e-10 * mkt_norm {
        return Ok((res, jac, h_opt));
    }
    // Add exact second-order residual curvature sum_i w_i * r_i * H^(i) via Dual2<4> blocks.
    let mut b0 = 0;
    while b0 < p_dim {
        let len0 = (p_dim - b0).min(2);
        let mut b1 = b0;
        while b1 < p_dim {
            let len1 = (p_dim - b1).min(2);
            let mut theta_d2 = vec![Dual2::<4>::from_value(0.0); p_dim];
            for (j, slot) in theta_d2.iter_mut().enumerate() {
                *slot = Dual2::from_value(theta[j]);
            }
            for k in 0..len0 {
                theta_d2[b0 + k] = Dual2::variable(theta[b0 + k], k);
            }
            if b1 > b0 {
                for k in 0..len1 {
                    theta_d2[b1 + k] = Dual2::variable(theta[b1 + k], len0 + k);
                }
            }
            let model_d2 = layout.apply_theta(base_d2, &theta_d2)?;
            for i in 0..m_q {
                let wr = weights[i] * res[i];
                if wr.abs() <= 1e-24 {
                    continue;
                }
                let px = insts_d2[i].price(&model_d2, fourier)?;
                if b1 == b0 {
                    for a in 0..len0 {
                        for b in 0..len0 {
                            h_opt[(b0 + a, b0 + b)] += wr * px.d2[a][b];
                        }
                    }
                } else {
                    for a in 0..len0 {
                        for b in 0..len1 {
                            let v = wr * px.d2[a][len0 + b];
                            h_opt[(b0 + a, b1 + b)] += v;
                            h_opt[(b1 + b, b0 + a)] += v;
                        }
                    }
                }
            }
            b1 += len1;
        }
        b0 += len0;
    }
    Ok((res, jac, h_opt))
}

/// Equilibrated Levenberg–Marquardt + SVD-guarded [`IftSystemSensitivity`] joint calibration
/// of piecewise $\sigma_I(t_k)$ and $(\kappa_v, \xi_v, \rho_{IV})$ to multi-expiry ZC CPI and
/// YoY option smiles, with full generic `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) AD lifting.
pub fn calibrate_sv_jy_smile<T: Real>(
    initial_model: &SvJyModel<T>,
    quotes: &[SvJyCalibrationQuote<T>],
    cfg: &SvJyCalibrationConfig,
) -> SvJyResult<SvJyCalibrationResult<T>> {
    TapeScope::rollback_on_err(|| {
        cfg.fourier.validate()?;
        ensure(
            cfg.tol.is_finite()
                && cfg.tol > 0.0
                && cfg.max_iter > 0
                && cfg.max_condition_number.is_finite()
                && cfg.max_condition_number > 1.0,
            SvJyInflationError::InvalidCalibration("invalid tolerances or iteration budget"),
        )?;
        let n_sig = initial_model.params().sigma_i.sigmas.len();
        let sig_indices: Vec<usize> = if cfg.sigma_i_indices.is_empty() {
            (0..n_sig).collect()
        } else {
            for (pos, &i) in cfg.sigma_i_indices.iter().enumerate() {
                ensure(
                    i < n_sig && !cfg.sigma_i_indices[..pos].contains(&i),
                    SvJyInflationError::InvalidCalibration(
                        "duplicate or out-of-range sigma_i index",
                    ),
                )?;
            }
            cfg.sigma_i_indices.clone()
        };

        let mut params = Vec::new();
        let mut lo = Vec::new();
        let mut hi = Vec::new();
        for i in sig_indices {
            params.push(CalibParamKind::SigmaI(i));
            lo.push(1e-5);
            hi.push(2.0);
        }
        if cfg.calibrate_kappa_v {
            params.push(CalibParamKind::KappaV);
            lo.push(1e-3);
            hi.push(15.0);
        }
        if cfg.calibrate_xi_v {
            params.push(CalibParamKind::XiV);
            lo.push(1e-4);
            hi.push(5.0);
        }
        if cfg.calibrate_rho_iv {
            let (r_lo, r_hi) = initial_model.params().corr.admissible_rho_iv_bounds()?;
            let mid = 0.5 * (r_lo + r_hi);
            let half = 0.5 * (r_hi - r_lo) * 0.998;
            params.push(CalibParamKind::RhoIv);
            lo.push(mid - half);
            hi.push(mid + half);
        }
        let layout = CalibLayout { params, lo, hi };
        let (p_dim, m_q) = (layout.dim(), quotes.len());
        ensure(
            p_dim > 0 && m_q >= p_dim,
            SvJyInflationError::InvalidCalibration(
                "need at least as many quotes as free parameters",
            ),
        )?;
        ensure(
            quotes.iter().all(|q| {
                q.market_price.all_lanes_finite()
                    && q.market_price.val() >= 0.0
                    && q.weight.is_finite()
                    && q.weight > 0.0
            }),
            SvJyInflationError::InvalidCalibration("invalid market price or quote weight"),
        )?;

        let base0 = initial_model.map_scalars(Real::val);
        let insts0: Vec<_> = quotes
            .iter()
            .map(|q| q.instrument.map_scalars(Real::val))
            .collect();
        let base_d8 = base0.map_scalars(Dual::<8>::from_value);
        let insts_d8: Vec<_> = quotes
            .iter()
            .map(|q| q.instrument.map_scalars(|x| Dual::<8>::from_value(x.val())))
            .collect();
        let prices0: Vec<f64> = quotes.iter().map(|q| q.market_price.val()).collect();
        let weights: Vec<f64> = quotes.iter().map(|q| q.weight).collect();

        // 1. Column-equilibrated damped Levenberg–Marquardt in unconstrained tanh coordinates.
        let init_phys = layout.extract(&base0);
        let mut u: Vec<f64> = (0..p_dim)
            .map(|i| layout.phys_to_u(init_phys[i], i))
            .collect();
        let (mut res, mut jac) = eval_res_and_jac_dual(
            &base_d8,
            &insts_d8,
            &prices0,
            &weights,
            &layout,
            &u,
            true,
            cfg.fourier,
        )?;
        let mut cost = 0.5 * res.norm_squared();
        let mut lambda = 1e-3_f64;
        let mut iterations = 0usize;

        for iter in 0..cfg.max_iter {
            iterations = iter + 1;
            let grad = jac.transpose() * &res;
            if grad.amax() <= cfg.tol * (1.0 + cost.sqrt()) || res.norm() <= cfg.tol {
                break;
            }
            // Column equilibration d_j = ||J_{:,j}||_2.
            let mut col_scale = vec![1.0_f64; p_dim];
            for (j, slot) in col_scale.iter_mut().enumerate().take(p_dim) {
                let nrm = jac.column(j).norm();
                *slot = if nrm > 1e-12 { nrm } else { 1.0 };
            }
            let mut j_eq = jac.clone();
            for j in 0..p_dim {
                let inv = 1.0 / col_scale[j];
                for i in 0..m_q {
                    j_eq[(i, j)] *= inv;
                }
            }
            let jt_j = j_eq.transpose() * &j_eq;
            let rhs = -(j_eq.transpose() * &res);

            let mut accepted = false;
            for _ in 0..16 {
                let mut a_sys = jt_j.clone();
                for j in 0..p_dim {
                    a_sys[(j, j)] += lambda * a_sys[(j, j)].max(1.0);
                }
                let step_eq = match a_sys.clone().cholesky() {
                    Some(ch) => ch.solve(&rhs),
                    None => a_sys.svd(true, true).solve(&rhs, 1e-12).map_err(|_| {
                        SvJyInflationError::CalibrationFailed("LM linear solve failed")
                    })?,
                };
                let mut cand_u = u.clone();
                let mut step_norm_sq = 0.0;
                for j in 0..p_dim {
                    let du = (step_eq[j] / col_scale[j]).clamp(-2.5, 2.5);
                    cand_u[j] = (u[j] + du).clamp(-12.0, 12.0);
                    step_norm_sq += du * du;
                }
                if step_norm_sq.sqrt() <= 1e-15 {
                    accepted = true;
                    break;
                }
                if let Ok(cand_res) = eval_res_f64(
                    &base0,
                    &insts0,
                    &prices0,
                    &weights,
                    &layout,
                    &cand_u,
                    true,
                    cfg.fourier,
                ) {
                    let cand_cost = 0.5 * cand_res.norm_squared();
                    if cand_cost < cost {
                        let (new_res, new_jac) = eval_res_and_jac_dual(
                            &base_d8,
                            &insts_d8,
                            &prices0,
                            &weights,
                            &layout,
                            &cand_u,
                            true,
                            cfg.fourier,
                        )?;
                        u = cand_u;
                        res = new_res;
                        jac = new_jac;
                        cost = 0.5 * res.norm_squared();
                        lambda = (lambda * 0.3).max(1e-12);
                        accepted = true;
                        break;
                    }
                }
                lambda *= 5.0;
                if lambda > 1e12 {
                    break;
                }
            }
            if !accepted {
                break;
            }
        }

        // 2. Physical-coordinate Gauss-Newton polish for exact stationarity.
        let mut theta: Vec<f64> = (0..p_dim).map(|i| layout.u_to_phys(u[i], i)).collect();
        for _ in 0..8 {
            let (r_p, j_p) = eval_res_and_jac_dual(
                &base_d8,
                &insts_d8,
                &prices0,
                &weights,
                &layout,
                &theta,
                false,
                cfg.fourier,
            )?;
            let g_p = j_p.transpose() * &r_p;
            if g_p.amax() <= 1e-13 * (1.0 + r_p.norm()) {
                break;
            }
            let Ok((inv_jtj, _)) =
                svd_guarded_inverse(&(j_p.transpose() * &j_p), cfg.max_condition_number)
            else {
                break;
            };
            let step = -inv_jtj * g_p;
            let mut alpha = 1.0_f64;
            let mut improved = false;
            let cur_c = r_p.norm_squared();
            for _ in 0..8 {
                let cand: Vec<f64> = (0..p_dim).map(|i| theta[i] + alpha * step[i]).collect();
                if layout.is_interior(&cand)
                    && let Ok(rc) = eval_res_f64(
                        &base0,
                        &insts0,
                        &prices0,
                        &weights,
                        &layout,
                        &cand,
                        false,
                        cfg.fourier,
                    )
                    && rc.norm_squared() <= cur_c
                {
                    theta = cand;
                    improved = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !improved {
                break;
            }
        }

        ensure(
            layout.is_interior(&theta),
            SvJyInflationError::CalibrationFailed("optimum hit parameter boundary; IFT invalid"),
        )?;

        // 3. Exact optimality Hessian H_opt = J^T J + sum_i w_i r_i H^(i) + SVD guard + IftSystemSensitivity.
        let base_d2 = base0.map_scalars(Dual2::<4>::from_value);
        let insts_d2: Vec<_> = quotes
            .iter()
            .map(|q| {
                q.instrument
                    .map_scalars(|x| Dual2::<4>::from_value(x.val()))
            })
            .collect();
        let (r_opt, j_opt, h_opt) = eval_hessian_opt(
            &base_d2,
            &insts_d2,
            &prices0,
            &weights,
            &layout,
            &theta,
            cfg.fourier,
        )?;
        let g_opt = j_opt.transpose() * &r_opt;
        let mkt_norm = prices0
            .iter()
            .zip(&weights)
            .map(|(p, w)| (w * p).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let grad_tol = cfg.tol.sqrt().max(cfg.tol);
        ensure(
            g_opt.norm() <= grad_tol * (mkt_norm + r_opt.norm()).max(1e-12),
            SvJyInflationError::CalibrationFailed("did not converge to stationary point"),
        )?;

        let (inv_h, cond_h) = svd_guarded_inverse(&h_opt, cfg.max_condition_number)?;
        // J_q = d(g)/d(q_mkt) = -J^T W (since r_i = w_i (P_i - q_i) and g = J^T r).
        let mut j_q = DMatrix::<f64>::zeros(p_dim, m_q);
        for a in 0..p_dim {
            for i in 0..m_q {
                j_q[(a, i)] = -j_opt[(i, a)] * weights[i];
            }
        }
        // Row-equilibrate (H_opt, J_q) before building IftSystemSensitivity.
        let mut h_eq = h_opt.clone();
        let mut jq_eq = j_q.clone();
        for a in 0..p_dim {
            let s = h_opt[(a, a)].abs().sqrt().max(1e-30);
            for b in 0..p_dim {
                h_eq[(a, b)] /= s;
            }
            for i in 0..m_q {
                jq_eq[(a, i)] /= s;
            }
        }
        let sensitivity = IftSystemSensitivity::new(h_eq, jq_eq);

        // 4. Lift calibrated parameters into generic <T: Real> (Dual, Dual2, TapeVar) via IFT.
        let theta_t = lift_sv_jy_ift(
            initial_model,
            &layout,
            quotes,
            &weights,
            &theta,
            &inv_h,
            &j_q,
            cfg.fourier,
        )?;
        let model = layout.apply_theta(initial_model, &theta_t)?;
        let mut residuals = Vec::with_capacity(m_q);
        for (i, q) in quotes.iter().enumerate() {
            let px = q.instrument.price(&model, cfg.fourier)?;
            let r = (px - q.market_price) * weights[i];
            ensure(
                r.all_lanes_finite(),
                SvJyInflationError::NumericalFailure("non-finite residual after IFT lift"),
            )?;
            residuals.push(r);
        }
        let rmse = (r_opt.norm_squared() / (m_q as f64)).sqrt();
        let max_abs_error = r_opt.amax();
        Ok(SvJyCalibrationResult {
            model,
            rmse,
            max_abs_error,
            residuals,
            sensitivity,
            condition_number: cond_h,
            iterations,
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn lift_sv_jy_ift<T: Real>(
    init: &SvJyModel<T>,
    layout: &CalibLayout,
    quotes: &[SvJyCalibrationQuote<T>],
    weights: &[f64],
    theta_star: &[f64],
    inv_h: &DMatrix<f64>,
    j_q: &DMatrix<f64>,
    fourier: SvJyFourierConfig,
) -> SvJyResult<Vec<T>> {
    let p_dim = theta_star.len();
    let m_q = quotes.len();
    let mut theta_t: Vec<T> = theta_star.iter().copied().map(T::from_f64).collect();
    let any_price = quotes
        .iter()
        .any(|q| q.market_price.has_nonzero_derivative_lanes());
    let any_other = [
        init.params().kappa_n,
        init.params().kappa_r,
        init.params().kappa_v,
        init.params().theta_v,
        init.params().xi_v,
        init.params().v0,
        init.params().corr.rho_nr,
        init.params().corr.rho_ni,
        init.params().corr.rho_nv,
        init.params().corr.rho_ri,
        init.params().corr.rho_rv,
        init.params().corr.rho_iv,
    ]
    .iter()
    .chain(&init.params().sigma_n.sigmas)
    .chain(&init.params().sigma_r.sigmas)
    .chain(&init.params().sigma_i.sigmas)
    .any(Real::has_nonzero_derivative_lanes)
        || quotes.iter().any(|q| q.instrument.has_derivative_lanes());

    if !any_price && !any_other {
        return Ok(theta_t);
    }
    if !any_other && !T::needs_second_order() {
        // Exact single-shot linear IFT pullback for first-order Dual/TapeVar market-price sensitivities.
        let dth_dq = -inv_h * j_q;
        for a in 0..p_dim {
            for i in 0..m_q {
                let c = dth_dq[(a, i)];
                if c != 0.0 && quotes[i].market_price.has_nonzero_derivative_lanes() {
                    theta_t[a] += (quotes[i].market_price - quotes[i].market_price.val()) * c;
                }
            }
        }
        return Ok(theta_t);
    }

    // General 1-pass (first-order) / 2-pass (second-order) implicit Newton lift over <T: Real>.
    let passes = if T::needs_second_order() { 2 } else { 1 };
    let base_j = init.map_scalars(Jet1::constant);
    let insts_j: Vec<_> = quotes
        .iter()
        .map(|q| q.instrument.map_scalars(Jet1::constant))
        .collect();
    for _ in 0..passes {
        let mut g_t = Vec::with_capacity(p_dim);
        for a in 0..p_dim {
            let th_j: Vec<Jet1<T>> = theta_t
                .iter()
                .enumerate()
                .map(|(b, &v)| {
                    if b == a {
                        Jet1::variable(v)
                    } else {
                        Jet1::constant(v)
                    }
                })
                .collect();
            let model_j = layout.apply_theta(&base_j, &th_j)?;
            let mut ga = T::zero();
            for i in 0..m_q {
                let px = insts_j[i].price(&model_j, fourier)?;
                let w = weights[i];
                ga += (px.dv * w) * ((px.v - quotes[i].market_price) * w);
            }
            g_t.push(ga);
        }
        for a in 0..p_dim {
            for b in 0..p_dim {
                let c = inv_h[(a, b)];
                if c != 0.0 {
                    theta_t[a] -= (g_t[b] - g_t[b].val()) * c;
                }
            }
        }
    }
    ensure(
        all_finite(&theta_t),
        SvJyInflationError::NumericalFailure("non-finite IFT-lifted parameters"),
    )?;
    Ok(theta_t)
}

/// Minimal 1D tangent-over-`T` scalar used exclusively for exact nested-AD IFT lifts (`Dual2` / `TapeVar`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Jet1<T: Real> {
    v: T,
    dv: T,
}

impl<T: Real> PartialOrd for Jet1<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.v.partial_cmp(&other.v)
    }
}

impl<T: Real> std::fmt::Display for Jet1<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.v)
    }
}

impl<T: Real> Jet1<T> {
    #[inline]
    fn constant(v: T) -> Self {
        Self { v, dv: T::zero() }
    }
    #[inline]
    fn variable(v: T) -> Self {
        Self { v, dv: T::one() }
    }
}

impl<T: Real> std::ops::Add for Jet1<T> {
    type Output = Self;
    #[inline]
    fn add(self, r: Self) -> Self {
        Self {
            v: self.v + r.v,
            dv: self.dv + r.dv,
        }
    }
}
impl<T: Real> std::ops::Add<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn add(self, r: f64) -> Self {
        Self {
            v: self.v + r,
            dv: self.dv,
        }
    }
}
impl<T: Real> std::ops::Sub for Jet1<T> {
    type Output = Self;
    #[inline]
    fn sub(self, r: Self) -> Self {
        Self {
            v: self.v - r.v,
            dv: self.dv - r.dv,
        }
    }
}
impl<T: Real> std::ops::Sub<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn sub(self, r: f64) -> Self {
        Self {
            v: self.v - r,
            dv: self.dv,
        }
    }
}
impl<T: Real> std::ops::Mul for Jet1<T> {
    type Output = Self;
    #[inline]
    fn mul(self, r: Self) -> Self {
        Self {
            v: self.v * r.v,
            dv: self.dv * r.v + self.v * r.dv,
        }
    }
}
impl<T: Real> std::ops::Mul<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn mul(self, r: f64) -> Self {
        Self {
            v: self.v * r,
            dv: self.dv * r,
        }
    }
}
impl<T: Real> std::ops::Div for Jet1<T> {
    type Output = Self;
    #[inline]
    fn div(self, r: Self) -> Self {
        let q = self.v / r.v;
        Self {
            v: q,
            dv: (self.dv - q * r.dv) / r.v,
        }
    }
}
impl<T: Real> std::ops::Div<f64> for Jet1<T> {
    type Output = Self;
    #[inline]
    fn div(self, r: f64) -> Self {
        Self {
            v: self.v / r,
            dv: self.dv / r,
        }
    }
}
impl<T: Real> std::ops::Neg for Jet1<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            dv: -self.dv,
        }
    }
}
impl<T: Real> std::ops::AddAssign for Jet1<T> {
    #[inline]
    fn add_assign(&mut self, r: Self) {
        self.v += r.v;
        self.dv += r.dv;
    }
}
impl<T: Real> std::ops::SubAssign for Jet1<T> {
    #[inline]
    fn sub_assign(&mut self, r: Self) {
        self.v -= r.v;
        self.dv -= r.dv;
    }
}
impl<T: Real> std::ops::MulAssign for Jet1<T> {
    #[inline]
    fn mul_assign(&mut self, r: Self) {
        *self = *self * r;
    }
}
impl<T: Real> std::ops::DivAssign for Jet1<T> {
    #[inline]
    fn div_assign(&mut self, r: Self) {
        *self = *self / r;
    }
}
impl<T: Real> std::ops::AddAssign<f64> for Jet1<T> {
    #[inline]
    fn add_assign(&mut self, r: f64) {
        self.v = self.v + r;
    }
}
impl<T: Real> std::ops::SubAssign<f64> for Jet1<T> {
    #[inline]
    fn sub_assign(&mut self, r: f64) {
        self.v = self.v - r;
    }
}
impl<T: Real> std::ops::MulAssign<f64> for Jet1<T> {
    #[inline]
    fn mul_assign(&mut self, r: f64) {
        self.v = self.v * r;
        self.dv = self.dv * r;
    }
}
impl<T: Real> std::ops::DivAssign<f64> for Jet1<T> {
    #[inline]
    fn div_assign(&mut self, r: f64) {
        self.v = self.v / r;
        self.dv = self.dv / r;
    }
}

impl<T: Real> Real for Jet1<T> {
    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::constant(T::from_f64(v))
    }
    #[inline]
    fn val(self) -> f64 {
        self.v.val()
    }
    #[inline]
    fn zero() -> Self {
        Self::constant(T::zero())
    }
    #[inline]
    fn one() -> Self {
        Self::constant(T::one())
    }
    #[inline]
    fn abs(self) -> Self {
        if self.v.val() < 0.0 { -self } else { self }
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            dv: e * self.dv,
        }
    }
    #[inline]
    fn exp_m1(self) -> Self {
        Self {
            v: self.v.exp_m1(),
            dv: self.v.exp() * self.dv,
        }
    }
    #[inline]
    fn ln(self) -> Self {
        Self {
            v: self.v.ln(),
            dv: self.dv / self.v,
        }
    }
    #[inline]
    fn ln_1p(self) -> Self {
        Self {
            v: self.v.ln_1p(),
            dv: self.dv / (T::one() + self.v),
        }
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        Self {
            v: s,
            dv: self.dv / (s * 2.0),
        }
    }
    #[inline]
    fn sin(self) -> Self {
        Self {
            v: self.v.sin(),
            dv: self.v.cos() * self.dv,
        }
    }
    #[inline]
    fn cos(self) -> Self {
        Self {
            v: self.v.cos(),
            dv: -self.v.sin() * self.dv,
        }
    }
    #[inline]
    fn tan(self) -> Self {
        let t = self.v.tan();
        Self {
            v: t,
            dv: (T::one() + t * t) * self.dv,
        }
    }
    #[inline]
    fn atan(self) -> Self {
        Self {
            v: self.v.atan(),
            dv: self.dv / (T::one() + self.v * self.v),
        }
    }
    #[inline]
    fn sinh(self) -> Self {
        Self {
            v: self.v.sinh(),
            dv: self.v.cosh() * self.dv,
        }
    }
    #[inline]
    fn cosh(self) -> Self {
        Self {
            v: self.v.cosh(),
            dv: self.v.sinh() * self.dv,
        }
    }
    #[inline]
    fn tanh(self) -> Self {
        let t = self.v.tanh();
        Self {
            v: t,
            dv: (T::one() - t * t) * self.dv,
        }
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        Self {
            v: self.v.mul_add(a.v, b.v),
            dv: self.dv * a.v + self.v * a.dv + b.dv,
        }
    }
    #[inline]
    fn powf(self, n: f64) -> Self {
        Self {
            v: self.v.powf(n),
            dv: self.v.powf(n - 1.0) * n * self.dv,
        }
    }
    #[inline]
    fn pow(self, y: Self) -> Self {
        let p = self.v.pow(y.v);
        Self {
            v: p,
            dv: p * (y.dv * self.v.ln() + y.v * self.dv / self.v),
        }
    }
    #[inline]
    fn max_val(self, o: Self) -> Self {
        if self.v.val() >= o.v.val() { self } else { o }
    }
    #[inline]
    fn min_val(self, o: Self) -> Self {
        if self.v.val() <= o.v.val() { self } else { o }
    }
    #[inline]
    fn erf(self) -> Self {
        let c = 2.0 / std::f64::consts::PI.sqrt();
        Self {
            v: self.v.erf(),
            dv: (-self.v * self.v).exp() * c * self.dv,
        }
    }
    #[inline]
    fn erfc(self) -> Self {
        let c = -2.0 / std::f64::consts::PI.sqrt();
        Self {
            v: self.v.erfc(),
            dv: (-self.v * self.v).exp() * c * self.dv,
        }
    }
    #[inline]
    fn norm_cdf(self) -> Self {
        Self {
            v: self.v.norm_cdf(),
            dv: self.v.norm_pdf() * self.dv,
        }
    }
    #[inline]
    fn norm_pdf(self) -> Self {
        let p = self.v.norm_pdf();
        Self {
            v: p,
            dv: -self.v * p * self.dv,
        }
    }
    #[inline]
    fn all_lanes_finite(&self) -> bool {
        self.v.all_lanes_finite() && self.dv.all_lanes_finite()
    }
    #[inline]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.v.has_nonzero_derivative_lanes()
            || self.dv.val() != 0.0
            || self.dv.has_nonzero_derivative_lanes()
    }
    #[inline]
    fn needs_second_order() -> bool {
        T::needs_second_order()
    }
    fn lift_jet2<const K: usize>(inputs: &[Self; K], value: f64, jet: &ql_ad::Jet2Term<K>) -> Self {
        let vals: [T; K] = std::array::from_fn(|i| inputs[i].v);
        let v = T::lift_jet2(&vals, value, jet);
        let mut dv = T::zero();
        for i in 0..K {
            let mut gi = T::from_f64(jet.grad[i].to_f64());
            for j in 0..K {
                gi += (vals[j] - vals[j].val()) * jet.hess[i][j].to_f64();
            }
            dv += gi * inputs[i].dv;
        }
        Self { v, dv }
    }
}
