use ql_ad::{Real, ift_lift_1d};
use ql_instruments::OptionType;
use ql_math::{bivariate_normal_cdf, brent_solve, norm_cdf};
use ql_vol::black_scholes_price;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CompoundOptionSpec<T: Real> {
    pub mother_type: OptionType,
    pub daughter_type: OptionType,
    pub spot: T,
    pub strike_mother: T,
    pub strike_daughter: T,
    pub rate: T,
    pub div_yield: T,
    pub vol: T,
    pub expiry_mother: T,
    pub expiry_daughter: T,
}

#[inline]
fn degenerate_std<T: Real>(vol: T, tau: T) -> bool {
    tau.val() <= 0.0
        || vol.val() <= 0.0
        || (vol * vol).val() <= f64::MIN_POSITIVE
        || (vol.abs() * tau.max_val(T::zero()).sqrt()).val() <= 1e-150
}

fn daughter_delta<T: Real>(spot: T, spec: &CompoundOptionSpec<T>, tau: T) -> T {
    if degenerate_std(spec.vol, tau) {
        let sign = if spec.daughter_type.is_call() {
            1.0
        } else {
            -1.0
        };
        return T::from_f64(sign)
            * (-spec.div_yield * tau).exp()
            * if (spot - spec.strike_daughter).val() * sign > 0.0 {
                T::one()
            } else {
                T::zero()
            };
    }
    let std = spec.vol * tau.sqrt();
    let d1 = ((spot / spec.strike_daughter).ln()
        + (spec.rate - spec.div_yield + spec.vol * spec.vol * 0.5) * tau)
        / std;
    let sign = if spec.daughter_type.is_call() {
        1.0
    } else {
        -1.0
    };
    T::from_f64(sign) * (-spec.div_yield * tau).exp() * (T::from_f64(sign) * d1).norm_cdf()
}

/// Terminal continuation used when the daughter interval is zero (or
/// numerically underflows).  At the mother's exercise date the daughter is a
/// piecewise-linear payoff, so the compound payoff is a short combination of
/// ordinary calls/puts.  Keeping this in the AD type preserves spot/rate and
/// other active lanes instead of returning a detached scalar.
fn terminal_compound_value<T: Real>(spec: &CompoundOptionSpec<T>) -> T {
    let t = spec.expiry_mother.max_val(T::zero());
    let df_r = (-spec.rate * t).exp();
    let bs = |strike: T, is_call: bool| {
        if strike.val() <= 0.0 {
            if is_call {
                spec.spot * (-spec.div_yield * t).exp() - strike * df_r
            } else {
                T::zero()
            }
        } else {
            black_scholes_price(
                spec.spot,
                strike,
                spec.vol.max_val(T::zero()),
                t,
                spec.rate,
                spec.div_yield,
                is_call,
            )
        }
    };
    let k2 = spec.strike_daughter;
    let k1 = spec.strike_mother;
    let cash = k1 * df_r;
    if spec.daughter_type.is_call() {
        let daughter = bs(k2, true);
        let shifted = bs(k2 + k1, true);
        if spec.mother_type.is_call() {
            shifted
        } else {
            cash - daughter + shifted
        }
    } else {
        let shifted = if (k2 - k1).val() > 0.0 {
            bs(k2 - k1, false)
        } else {
            T::zero()
        };
        if spec.mother_type.is_call() {
            shifted
        } else {
            cash - bs(k2, false) + shifted
        }
    }
}

pub fn price_compound_option<T: Real>(spec: &CompoundOptionSpec<T>) -> T {
    let tau12 = spec.expiry_daughter - spec.expiry_mother;
    if degenerate_std(spec.vol, tau12) {
        return terminal_compound_value(spec);
    }
    if degenerate_std(spec.vol, spec.expiry_mother) {
        let t1 = spec.expiry_mother.max_val(T::zero());
        let tau_rem = (spec.expiry_daughter - t1).max_val(T::zero());
        let spot_t1 = spec.spot * ((spec.rate - spec.div_yield) * t1).exp();
        let d_val = black_scholes_price(
            spot_t1,
            spec.strike_daughter,
            spec.vol,
            tau_rem,
            spec.rate,
            spec.div_yield,
            spec.daughter_type.is_call(),
        );
        let payoff = if spec.mother_type.is_call() {
            (d_val - spec.strike_mother).max_val(T::zero())
        } else {
            (spec.strike_mother - d_val).max_val(T::zero())
        };
        return payoff * (-spec.rate * t1).exp();
    }
    let k1 = spec.strike_mother;
    let k2 = spec.strike_daughter;
    if k1.val() <= 0.0 {
        return if spec.mother_type.is_call() {
            black_scholes_price(
                spec.spot,
                k2,
                spec.vol,
                spec.expiry_daughter,
                spec.rate,
                spec.div_yield,
                spec.daughter_type.is_call(),
            ) - k1 * (-spec.rate * spec.expiry_mother).exp()
        } else {
            T::zero()
        };
    }
    if !spec.daughter_type.is_call() {
        let max_put = k2 * (-spec.rate * tau12).exp();
        if k1.val() >= max_put.val() {
            return if spec.mother_type.is_call() {
                T::zero()
            } else {
                k1 * (-spec.rate * spec.expiry_mother).exp()
                    - black_scholes_price(
                        spec.spot,
                        k2,
                        spec.vol,
                        spec.expiry_daughter,
                        spec.rate,
                        spec.div_yield,
                        false,
                    )
            };
        }
    }
    let f = |s: f64| {
        black_scholes_price(
            s,
            k2.val(),
            spec.vol.val(),
            tau12.val(),
            spec.rate.val(),
            spec.div_yield.val(),
            spec.daughter_type.is_call(),
        ) - k1.val()
    };
    let upper = 1e5_f64.max((k2.val() + k1.val()) * 100.0);
    let root = match brent_solve(f, 1e-10, upper, 1e-12, 200) {
        Ok(x) => x,
        Err(_) => {
            let mut x = k2.val().max(1e-8);
            for _ in 0..64 {
                let fx = f(x);
                let h = (x.abs() * 1e-5).max(1e-6);
                let dx = (f(x + h) - f(x - h)) / (2.0 * h);
                if !fx.is_finite() || !dx.is_finite() || dx.abs() < 1e-14 {
                    break;
                }
                let xn = (x - fx / dx).max(1e-10);
                if (xn - x).abs() < 1e-12 {
                    x = xn;
                    break;
                }
                x = xn;
            }
            x
        }
    };
    let d1_root = ((root / k2.val()).ln()
        + (spec.rate.val() - spec.div_yield.val() + 0.5 * spec.vol.val() * spec.vol.val())
            * tau12.val())
        / (spec.vol.val() * tau12.val().sqrt());
    let fxx = (-spec.div_yield.val() * tau12.val()).exp() * (-0.5 * d1_root * d1_root).exp()
        / (2.0 * std::f64::consts::PI).sqrt()
        / (root * spec.vol.val() * tau12.val().sqrt());
    let root_ad = ift_lift_1d(
        root,
        |x| {
            black_scholes_price(
                x,
                k2,
                spec.vol,
                tau12,
                spec.rate,
                spec.div_yield,
                spec.daughter_type.is_call(),
            ) - k1
        },
        daughter_delta(T::from_f64(root), spec, tau12),
        fxx,
    );
    let t1 = spec.expiry_mother;
    let t2 = spec.expiry_daughter;
    let drift_v = spec.rate - spec.div_yield + spec.vol * spec.vol * 0.5;
    let df_q2 = (-spec.div_yield * t2).exp();
    let df_r2 = (-spec.rate * t2).exp();
    let df_r1 = (-spec.rate * t1).exp();
    let sqrt1 = t1.sqrt();
    let sqrt2 = t2.sqrt();
    let rho = (t1 / t2).sqrt();
    // `e1`/`e2` are the two critical-boundary d-values at the mother's
    // exercise date.  Writing them in the usual S/S* form is important: it
    // keeps the Geske put-call identities exact and gives a smooth lifted
    // derivative when the critical spot is obtained by IFT.
    let e1 = ((spec.spot / root_ad).ln() + drift_v * t1) / (spec.vol * sqrt1);
    let e2 = e1 - spec.vol * sqrt1;
    let dp = ((spec.spot / k2).ln() + drift_v * t2) / (spec.vol * sqrt2);
    let dm = dp - spec.vol * sqrt2;
    let (call_on_daughter, daughter_vanilla) = if spec.daughter_type.is_call() {
        (
            spec.spot * df_q2 * bivariate_normal_cdf(dp, e1, rho)
                - k2 * df_r2 * bivariate_normal_cdf(dm, e2, rho)
                - k1 * df_r1 * e2.norm_cdf(),
            black_scholes_price(spec.spot, k2, spec.vol, t2, spec.rate, spec.div_yield, true),
        )
    } else {
        (
            k2 * df_r2 * bivariate_normal_cdf(-dm, -e2, rho)
                - spec.spot * df_q2 * bivariate_normal_cdf(-dp, -e1, rho)
                - k1 * df_r1 * (-e2).norm_cdf(),
            black_scholes_price(
                spec.spot,
                k2,
                spec.vol,
                t2,
                spec.rate,
                spec.div_yield,
                false,
            ),
        )
    };
    if spec.mother_type.is_call() {
        call_on_daughter
    } else {
        // Geske's compound put-call parity is exact for either daughter:
        // C_on_X - P_on_X = X - K1 exp(-r T1).
        call_on_daughter - daughter_vanilla + k1 * df_r1
    }
}
// Haug (2007) & Bouzoubaa–Osseiran (2010) Geske (1979) Compound Option
// (`Call-on-Call` & `Put-on-Call`) Critical-Spot Inversion & Parity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeskeCompoundOptionSpec<T: Real = f64> {
    pub spot_price_s0: T,
    pub compound_strike_k1: T,
    pub underlying_strike_k2: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub volatility: T,
    pub compound_expiry_t1: T,
    pub underlying_expiry_t2: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeskeCompoundOptionReport<T: Real = f64> {
    pub critical_spot_s_star: T,
    pub critical_spot_inversion_error: T,
    pub temporal_correlation_rho12: T,
    pub underlying_bs_call_price: T,
    pub call_on_call_price: T,
    pub put_on_call_price: T,
    pub geske_compound_parity_error: T,
}

fn evaluate_geske_compound_call_and_put_on_call_bs_call<T: Real>(
    s: T,
    k: T,
    r: T,
    q: T,
    v: T,
    tau: T,
) -> (T, T) {
    let std = v * tau.sqrt();
    let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * v * v) * tau) / std;
    let d2 = d1 - std;
    let df_q = (-q * tau).exp();
    let df_r = (-r * tau).exp();
    let delta = df_q * norm_cdf(d1);
    let price = s * delta - k * df_r * norm_cdf(d2);
    (price, delta)
}

fn evaluate_geske_compound_call_and_put_on_call_bvn_cdf<T: Real>(a: T, b: T, rho: T) -> T {
    let r = rho.max_val(T::from_f64(-0.995)).min_val(T::from_f64(0.995));
    ql_math::bivariate_normal_cdf(a, b, r)
}

pub fn evaluate_geske_compound_call_and_put_on_call<T: Real>(
    spec: &GeskeCompoundOptionSpec<T>,
) -> GeskeCompoundOptionReport<T> {
    let s0 = spec.spot_price_s0.max_val(T::from_f64(1e-4));
    let k1 = spec.compound_strike_k1.max_val(T::from_f64(1e-4));
    let k2 = spec.underlying_strike_k2.max_val(T::from_f64(1e-4));
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let v = spec.volatility.max_val(T::from_f64(1e-4));
    let t1 = spec.compound_expiry_t1.max_val(T::from_f64(0.05));
    let t2 = spec.underlying_expiry_t2.max_val(t1 + T::from_f64(0.05));
    let tau21 = t2 - t1;

    // 6-step Newton inversion for critical underlying price S^* at T_1 where C_BS(S^*, K_2, T_2-T_1) = K_1:
    let mut s_star = k2 + k1;
    for _ in 0..6 {
        let (c_val, c_del) =
            evaluate_geske_compound_call_and_put_on_call_bs_call(s_star, k2, r, q, v, tau21);
        s_star =
            (s_star - (c_val - k1) / c_del.max_val(T::from_f64(1e-6))).max_val(T::from_f64(1e-4));
    }
    let (c_check, _) =
        evaluate_geske_compound_call_and_put_on_call_bs_call(s_star, k2, r, q, v, tau21);
    let inv_err = (c_check - k1).abs();

    let rho = (t1 / t2).sqrt();
    let (c_under, _) = evaluate_geske_compound_call_and_put_on_call_bs_call(s0, k2, r, q, v, t2);

    // Geske (1979) exact closed-form bivariate normal pricing for Call-on-Call & Put-on-Call:
    let std1 = v * t1.sqrt();
    let std2 = v * t2.sqrt();
    let drift_v = r - q + T::from_f64(0.5) * v * v;
    let a1 = ((s0 / s_star).ln() + drift_v * t1) / std1;
    let a2 = a1 - std1;
    let b1 = ((s0 / k2).ln() + drift_v * t2) / std2;
    let b2 = b1 - std2;
    let df_q2 = (-q * t2).exp();
    let df_r2 = (-r * t2).exp();
    let df_r1 = (-r * t1).exp();

    let cc = s0 * df_q2 * evaluate_geske_compound_call_and_put_on_call_bvn_cdf(a1, b1, rho)
        - k2 * df_r2 * evaluate_geske_compound_call_and_put_on_call_bvn_cdf(a2, b2, rho)
        - k1 * df_r1 * norm_cdf(a2);
    let pc = k2 * df_r2 * evaluate_geske_compound_call_and_put_on_call_bvn_cdf(-a2, b2, -rho)
        - s0 * df_q2 * evaluate_geske_compound_call_and_put_on_call_bvn_cdf(-a1, b1, -rho)
        + k1 * df_r1 * norm_cdf(-a2);
    let parity_err = ((cc - pc) - (c_under - k1 * df_r1)).abs();

    GeskeCompoundOptionReport {
        critical_spot_s_star: s_star,
        critical_spot_inversion_error: inv_err,
        temporal_correlation_rho12: rho,
        underlying_bs_call_price: c_under,
        call_on_call_price: cc,
        put_on_call_price: pc,
        geske_compound_parity_error: parity_err,
    }
}
