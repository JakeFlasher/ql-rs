use super::try_ift_lift_1d_iterated;
use crate::{Real, ScaledJetCoeff as Wide};

#[derive(Clone, Debug, PartialEq)]
pub struct PenmanDamodaranResidualIncomeIerpSpec<T: Real = f64> {
    pub initial_book_value: T,
    pub forecast_roe_schedule: Vec<T>,
    pub payout_ratio_schedule: Vec<T>,
    pub terminal_roe: T,
    pub terminal_growth_rate: T,
    pub risk_free_rate: T,
    pub equity_beta: T,
    pub observed_market_price: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenmanDamodaranResidualIncomeIerpReport<T: Real = f64> {
    pub implied_erp: T,
    pub implied_cost_of_equity: T,
    pub riv_intrinsic_value: T,
    pub ddm_intrinsic_value: T,
    pub riv_ddm_clean_surplus_error: T,
    pub ohlson_juettner_aeg_value: T,
    pub d_ierp_d_market_price: T,
    pub d_ierp_d_risk_free_rate: T,
    pub d_ierp_d_terminal_growth: T,
}
// The terminal dividend is earned one period after the last forecast.
// In extreme units differentiate V / price against spread / initial_spread.
fn dividend_value<const SLOPE: bool, T: Real>(
    flows: &[(T, T)],
    terminal: T,
    growth: T,
    spread: T,
    cash: Option<f64>,
) -> (T, T) {
    let factor = (growth + 1.) + spread;
    let mut value = if let Some(unit) = cash {
        (terminal / unit) / spread
    } else {
        terminal / spread
    };
    let mut slope = if !SLOPE {
        T::zero()
    } else if cash.is_some() {
        -value
    } else {
        -value / spread
    };
    for &(d, _) in flows.iter().rev() {
        let d = if let Some(unit) = cash { d / unit } else { d };
        value = if !(value.val() + d.val()).is_finite() && factor.val() > 1. {
            value / factor + d / factor
        } else {
            (value + d) / factor
        };
        if SLOPE {
            slope = if cash.is_some() {
                slope / factor - value * (spread / factor)
            } else {
                (slope - value) / factor
            };
        }
    }
    (value, slope)
}

// Search directly in the positive spread r−g. The sign of an overflowing
// perpetuity at the open endpoint still brackets a finite price.
fn income_spread(growth: f64, residual: impl Fn(f64) -> f64) -> Result<f64, &'static str> {
    let mut lo = 0_f64.next_up();
    let mut hi = (0.25 - growth).max(1.);
    let mut low = residual(lo);
    let mut high = residual(hi);
    if low == 0. {
        return Ok(lo);
    }
    while high != 0. && high.is_sign_positive() == low.is_sign_positive() {
        if high.is_nan() || low.is_nan() || hi == f64::MAX {
            return Err("residual-income root is not bracketed");
        }
        hi = (hi * 2.).min(f64::MAX);
        high = residual(hi);
    }
    if high.is_nan() || low.is_nan() {
        return Err("non-finite residual-income residual");
    }
    while high != 0. {
        let mid = lo.midpoint(hi);
        if mid == lo || mid == hi {
            break;
        }
        let f = residual(mid);
        if f.is_nan() {
            return Err("non-finite residual-income residual");
        }
        if f == 0. {
            return Ok(mid);
        }
        if f.is_sign_positive() == low.is_sign_positive() {
            lo = mid;
            low = f;
        } else {
            hi = mid;
            high = f;
        }
    }
    Ok(if low.abs() < high.abs() { lo } else { hi })
}

// Group the opening book with future residual income when they nearly
// cancel. If V/B = 1 + RI/B, clean surplus gives the one-period update
// [p·ROE + (1 + (1−p)·ROE) (V_next/B_next)] / (1 + r).
fn grouped_income<T: Real>(s: &PenmanDamodaranResidualIncomeIerpSpec<T>, spread: f64) -> f64 {
    let w = Wide::from_f64;
    let one = w(1.);
    let g = w(s.terminal_growth_rate.val());
    let mut ratio = (w(s.terminal_roe.val()) - g) / spread;
    let discount = (one + g) + w(spread);
    for (&roe, &pay) in s
        .forecast_roe_schedule
        .iter()
        .zip(&s.payout_ratio_schedule)
        .rev()
    {
        let (roe, pay) = (w(roe.val()), w(pay.val()));
        ratio = (roe * pay + (one + roe * (one - pay)) * ratio) / discount;
    }
    (ratio * s.initial_book_value.val()).to_f64()
}

/// Checked simple-root calibration, with the financial dependence of the
/// cost-of-equity slope retained in the implicit lift. Empty schedules
/// start the terminal ROE and growth policy immediately.
pub fn try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift<T: Real>(
    s: &PenmanDamodaranResidualIncomeIerpSpec<T>,
) -> Result<PenmanDamodaranResidualIncomeIerpReport<T>, &'static str> {
    crate::TapeScope::rollback_on_err(|| {
        let fields = [
            s.initial_book_value,
            s.terminal_roe,
            s.terminal_growth_rate,
            s.risk_free_rate,
            s.equity_beta,
            s.observed_market_price,
        ];
        if fields
            .iter()
            .chain(&s.forecast_roe_schedule)
            .chain(&s.payout_ratio_schedule)
            .any(|x| !x.all_lanes_finite())
            || s.equity_beta.val() == 0.0
            || s.terminal_growth_rate.val() <= -1.0
            || s.initial_book_value.val() <= 0.0
            || s.observed_market_price.val() <= 0.0
            || s.forecast_roe_schedule.len() != s.payout_ratio_schedule.len()
        {
            return Err("invalid or unidentifiable residual-income inputs");
        }
        let mut book = s.initial_book_value;
        let mut flows = Vec::with_capacity(s.forecast_roe_schedule.len());
        for (&roe, &pay) in s.forecast_roe_schedule.iter().zip(&s.payout_ratio_schedule) {
            let earnings = roe * book;
            let dividend = pay * earnings;
            flows.push((dividend, book));
            // A loss close to 100% can erase the next book if earnings
            // are rounded before adding them to the opening balance.
            book = if roe.val() < 0. {
                roe.mul_add(book, book) - dividend
            } else {
                book + (earnings - dividend)
            };
        }
        let g = s.terminal_growth_rate;
        let terminal = (s.terminal_roe - g) * book;
        let price = s.observed_market_price;
        let mut cash = None;
        let spread = if flows.is_empty() {
            terminal / price
        } else {
            let scalar: Vec<_> = flows.iter().map(|(d, b)| (d.val(), b.val())).collect();
            let residual = |z| {
                dividend_value::<false, _>(&scalar, terminal.val(), g.val(), z, None).0
                    - price.val()
            };
            let root = income_spread(g.val(), residual)?;
            if ![root, price.val()]
                .into_iter()
                .all(crate::dual::lane_in_division_box)
            {
                cash = Some(price.val());
            }
            let (_, slope) =
                dividend_value::<true, _>(&scalar, terminal.val(), g.val(), root, cash);
            let (initial, step, quote) = if let Some(unit) = cash {
                (1., root, price / unit)
            } else {
                (root, 1., price)
            };
            try_ift_lift_1d_iterated(initial, slope, |x| {
                dividend_value::<false, _>(&flows, terminal, g, x * step, cash).0 - quote
            })
            .map(|x| x * step)
            .map_err(|_| "unidentifiable residual-income root")?
        };
        let re = g + spread;
        if re.val() <= g.val() {
            return Err("unrepresentable cost of equity above terminal growth");
        }
        // Even when r rounds to an input rate, its spread above g can
        // still be material to both the premium and residual income.
        let erp = ((g - s.risk_free_rate) + spread) / s.equity_beta;
        let (value, dv) = dividend_value::<true, _>(&flows, terminal, g, spread, cash);
        let ddm = value.val() * cash.unwrap_or(1.);
        if (ddm - price.val()).abs() > 1e-10 * price.val() {
            return Err("residual-income root residual exceeds tolerance");
        }

        // Independently discount residual income. At fixed r the terminal
        // growth partial is the discounted terminal RI divided by (r−g)².
        let excess = (s.terminal_roe - g) - spread;
        let mut income = excess.val() * book.val() / spread.val();
        let mut dg = if let Some(unit) = cash {
            excess * (book / unit) / spread
        } else {
            (excess * book / spread) / spread
        };
        let factor = (g + 1.) + spread;
        for (&roe, &(_, start)) in s.forecast_roe_schedule.iter().zip(&flows).rev() {
            let excess = (roe.val() - g.val()) - spread.val();
            income = excess.mul_add(start.val(), income) / factor.val();
            dg /= factor;
        }
        let (dr_dp, dr_dg) = if flows.is_empty() {
            (-spread / price, T::one() - book / price)
        } else {
            let weight = if let Some(unit) = cash {
                spread / unit
            } else {
                T::one()
            };
            (weight / dv, -dg / dv)
        };
        let mut riv = s.initial_book_value.val() + income;
        if !riv.is_finite() || (riv - ddm).abs() > 32. * f64::EPSILON * ddm.abs() {
            riv = grouped_income(s, spread.val());
        }
        // The implicit root enforces V(r*(θ), θ) = price(θ). Keep the
        // two independently evaluated marks, and use this identity for
        // their total derivatives near a small cost-growth spread.
        let risk = price - price.val();
        let calibrated_ddm = T::from_f64(ddm) + risk;
        let report = PenmanDamodaranResidualIncomeIerpReport {
            implied_erp: erp,
            implied_cost_of_equity: re,
            riv_intrinsic_value: T::from_f64(riv) + risk,
            ddm_intrinsic_value: calibrated_ddm,
            riv_ddm_clean_surplus_error: T::from_f64((riv - ddm).abs()),
            // E_t + r D_{t−1} − (1+r) E_{t−1} telescopes with
            // capitalized first earnings to r·DDM before division by r.
            // Use this identity at all rates, including the removable zero.
            ohlson_juettner_aeg_value: calibrated_ddm,
            d_ierp_d_market_price: dr_dp / s.equity_beta,
            d_ierp_d_risk_free_rate: -T::one() / s.equity_beta,
            d_ierp_d_terminal_growth: dr_dg / s.equity_beta,
        };
        if [
            report.implied_erp,
            report.implied_cost_of_equity,
            report.riv_intrinsic_value,
            report.ddm_intrinsic_value,
            report.riv_ddm_clean_surplus_error,
            report.ohlson_juettner_aeg_value,
            report.d_ierp_d_market_price,
            report.d_ierp_d_risk_free_rate,
            report.d_ierp_d_terminal_growth,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            Err("non-finite residual-income valuation")
        } else {
            Ok(report)
        }
    })
}

pub fn solve_penman_damodaran_riv_aeg_and_implied_erp_ift<T: Real>(
    s: &PenmanDamodaranResidualIncomeIerpSpec<T>,
) -> PenmanDamodaranResidualIncomeIerpReport<T> {
    try_solve_penman_damodaran_riv_aeg_and_implied_erp_ift(s)
        .expect("invalid residual-income calibration; use the checked sibling")
}
