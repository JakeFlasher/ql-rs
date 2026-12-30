//! Dated state derivatives of unsettled cashflows, shared by scalar and tiled replay.

use super::*;

struct Payment<'a, S> {
    time: f64,
    state: &'a [S],
    growth: S,
}

struct Window<'a, P: GradPricingOps> {
    ctx: &'a P,
    window: CashflowWindow,
    grid: &'a [f64],
    states: &'a [P::S],
    stride: usize,
    nums: &'a [P::S],
    num_stride: usize,
    n_hi: P::S,
}

type Emit<'a, S> = dyn FnMut(f64, usize, S) + 'a;

impl<'a, P: GradPricingOps> Window<'a, P> {
    fn payment(&self, t: f64) -> Option<Payment<'a, P::S>> {
        if !self.window.contains(t) {
            return None;
        }
        let k = nearest_time_index(self.grid, t)?;
        let growth = if self.window.needs_carry(t) {
            self.n_hi / self.nums[k * self.num_stride]
        } else {
            self.ctx.one()
        };
        Some(Payment {
            time: t,
            state: &self.states[k * self.stride..],
            growth,
        })
    }

    fn fixing(&self, t: f64, payment: &Payment<'a, P::S>) -> &'a [P::S] {
        nearest_time_index(self.grid, t).map_or(payment.state, |k| &self.states[k * self.stride..])
    }

    // Differentiate the two numeraire dates separately. A past payment
    // remains in the margin window after its fixing has become historical.
    fn cash(&self, pay: &Payment<'_, P::S>, amount: P::S, ccy: usize, emit: &mut Emit<'_, P::S>) {
        let c = self.ctx;
        if ccy != 0 {
            emit(pay.time, c.fx_state_idx(ccy - 1), amount);
        }
        if self.window.needs_carry(pay.time) {
            let z = c.ir_state_idx(0);
            emit(self.window.end, z, c.ir_h(0, self.window.end) * amount);
            emit(pay.time, z, -c.ir_h(0, pay.time) * amount);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn leg(
        &self,
        ccy: usize,
        notional: P::S,
        start: f64,
        dates: &[f64],
        accruals: &[f64],
        leg: XccyLegKind,
        initial: bool,
        principal: bool,
        reset_fx: Option<usize>,
        emit: &mut Emit<'_, P::S>,
    ) {
        let c = self.ctx;
        if initial && let Some(pay) = self.payment(start) {
            let currency = reset_fx.unwrap_or(ccy);
            let amount = -notional * c.fx_spot(pay.state, currency) * pay.growth;
            self.cash(&pay, amount, currency, emit);
        }
        let zi = c.ir_state_idx(ccy);
        for (j, (&t, &tau)) in dates.iter().zip(accruals).enumerate() {
            let Some(pay) = self.payment(t) else { continue };
            let s = if j == 0 { start } else { dates[j - 1] };
            let fixing = self.fixing(s, &pay);
            let fx = reset_fx.map_or_else(|| c.fx_spot(pay.state, ccy), |f| c.fx_spot(fixing, f));
            let base = notional * fx * pay.growth;
            let unit = match leg {
                XccyLegKind::Fixed { rate } => c.scalar(rate * tau),
                XccyLegKind::Floating { spread } => {
                    let (coupon, inv) = c.rates(ccy).coupon(s, t, fixing[zi], c.one());
                    emit(s, zi, c.ir_dh(ccy, s, t) * inv * base);
                    c.add_f64(coupon, spread * tau)
                }
            };
            let last = j + 1 == dates.len();
            let returns_principal = if last { principal } else { reset_fx.is_some() };
            let amount = if returns_principal {
                (unit + c.one()) * base
            } else {
                unit * base
            };
            self.cash(&pay, amount, ccy, emit);
            if let Some(f) = reset_fx {
                emit(s, c.fx_state_idx(f - 1), amount);
                if !last {
                    self.cash(
                        &pay,
                        -notional * c.fx_spot(pay.state, f) * pay.growth,
                        f,
                        emit,
                    );
                }
            }
        }
    }

    fn swap(
        &self,
        swap: &crate::cam_amc_cube::CamVanillaSwap,
        mask: P::S,
        emit: &mut Emit<'_, P::S>,
    ) {
        let amount = if swap.is_payer {
            swap.notional
        } else {
            -swap.notional
        };
        self.leg(
            swap.ccy_idx,
            self.ctx.scale(mask, amount),
            swap.start_time,
            &swap.payment_times,
            &swap.accruals,
            XccyLegKind::Floating {
                spread: -swap.fixed_rate,
            },
            false,
            false,
            None,
            emit,
        );
    }

    fn trade(
        &self,
        trade: &CgXvaTradeSpec,
        entry: &TradePrecompEntry<P::S>,
        emit: &mut Emit<'_, P::S>,
    ) {
        let c = self.ctx;
        match (trade, entry) {
            (CgXvaTradeSpec::VanillaSwap(s), _) => self.swap(s, c.one(), emit),
            (CgXvaTradeSpec::FxForward(f), _) => {
                let Some(pay) = self.payment(f.maturity) else {
                    return;
                };
                let sign = if f.receive_foreign { 1. } else { -1. };
                let spot = c.fx_spot(pay.state, f.foreign_ccy_idx);
                let foreign = c.scale(spot, sign * f.foreign_notional) * pay.growth;
                self.cash(&pay, foreign, f.foreign_ccy_idx, emit);
                self.cash(
                    &pay,
                    c.scale(pay.growth, -sign * f.domestic_notional),
                    0,
                    emit,
                );
            }
            (CgXvaTradeSpec::FxOption(o), _) => {
                let Some(pay) = self.payment(o.expiry) else {
                    return;
                };
                let spot = c.fx_spot(pay.state, o.foreign_ccy_idx);
                let diff = c.add_f64(spot, -o.strike);
                let sign = if o.is_long {
                    o.foreign_notional
                } else {
                    -o.foreign_notional
                };
                let amount = c.scale(pay.growth, sign);
                let units = if o.is_call {
                    c.select(diff, amount, c.zero())
                } else {
                    c.select(diff, c.zero(), -amount)
                };
                emit(
                    o.expiry,
                    c.fx_state_idx(o.foreign_ccy_idx - 1),
                    units * spot,
                );
                self.cash(&pay, units * diff, 0, emit);
            }
            (CgXvaTradeSpec::ConstNotionalXccy(x), _) => {
                let sign = if x.receive_foreign_leg { 1. } else { -1. };
                self.leg(
                    x.foreign_ccy_idx,
                    c.scalar(sign * x.foreign_notional),
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.foreign_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    None,
                    emit,
                );
                self.leg(
                    0,
                    c.scalar(-sign * x.domestic_notional),
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.domestic_leg,
                    x.exchange_initial_notional,
                    x.exchange_final_notional,
                    None,
                    emit,
                );
            }
            (CgXvaTradeSpec::MtmResetXccy(x), _) => {
                let n = c.scalar(if x.receive_foreign_leg {
                    x.foreign_notional
                } else {
                    -x.foreign_notional
                });
                // Both initial exchanges use the same starting spot.
                self.leg(
                    x.foreign_ccy_idx,
                    n,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.foreign_leg,
                    false,
                    x.exchange_final_notional,
                    None,
                    emit,
                );
                self.leg(
                    0,
                    -n,
                    x.start_time,
                    &x.payment_times,
                    &x.accruals,
                    x.domestic_leg,
                    false,
                    x.exchange_final_notional,
                    Some(x.foreign_ccy_idx),
                    emit,
                );
            }
            (
                CgXvaTradeSpec::Zciis(z),
                TradePrecompEntry::Zciis {
                    g0, delta_v_mat, ..
                },
            ) => {
                let Some(pay) = self.payment(z.maturity) else {
                    return;
                };
                let ccy = c.inf_currency_idx(z.inf_idx);
                let (zi, yi) = c.inf_state_indices(z.inf_idx);
                let h = c.inf_h(z.inf_idx, z.maturity);
                let ratio = *g0 * c.exp(h * pay.state[zi] - pay.state[yi] + *delta_v_mat);
                let fixed = ((1. + z.fixed_rate).ln() * z.fixed_term_years).exp();
                let n = if z.receive_inflation {
                    z.notional
                } else {
                    -z.notional
                };
                let base = c.scale(c.fx_spot(pay.state, ccy) * pay.growth, n);
                emit(pay.time, zi, h * ratio * base);
                emit(pay.time, yi, -ratio * base);
                self.cash(&pay, c.add_f64(ratio, -fixed) * base, ccy, emit);
            }
            (
                CgXvaTradeSpec::Cds(x),
                TradePrecompEntry::Cds {
                    hazards,
                    dv_s_at_start,
                    dv_t_mid_at_mid,
                    dv_t_pay_at_pay,
                    ..
                },
            ) => {
                let (zi, yi) = c.cr_state_indices(x.cr_idx);
                let n = if x.buy_protection {
                    x.notional
                } else {
                    -x.notional
                };
                for (j, (&t, &tau)) in x.payment_times.iter().zip(&x.accruals).enumerate() {
                    let s = if j == 0 {
                        x.start_time
                    } else {
                        x.payment_times[j - 1]
                    };
                    let mid = 0.5 * (s + t);
                    let h = c.cr_h(x.cr_idx, t);
                    if let Some(pay) = self.payment(mid) {
                        let fixing = self.fixing(s, &pay);
                        let hs = c.cr_h(x.cr_idx, s);
                        let a = -hs * fixing[zi] + fixing[yi] + dv_s_at_start[j];
                        let b = -h * pay.state[zi] + pay.state[yi] + dv_t_mid_at_mid[j];
                        let (qs, qt, mass) = c.cds_projection(hazards[j], a, b);
                        let net = 1. - x.recovery_rate - 0.5 * x.spread * tau;
                        let base = c.scale(c.fx_spot(pay.state, x.ccy_idx) * pay.growth, n * net);
                        emit(s, zi, -hs * qs * base);
                        emit(s, yi, qs * base);
                        emit(mid, zi, h * qt * base);
                        emit(mid, yi, -qt * base);
                        self.cash(&pay, mass * base, x.ccy_idx, emit);
                    }
                    if let Some(pay) = self.payment(t) {
                        let q = c.exp(
                            -h * pay.state[zi] + pay.state[yi] + dv_t_pay_at_pay[j]
                                - hazards[j].pay,
                        );
                        let amount = c.scale(
                            q * c.fx_spot(pay.state, x.ccy_idx) * pay.growth,
                            -n * x.spread * tau,
                        );
                        emit(t, zi, -h * amount);
                        emit(t, yi, amount);
                        self.cash(&pay, amount, x.ccy_idx, emit);
                    }
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn gap_gradients<P: GradPricingOps>(
    ctx: &P,
    trades: &[CgXvaTradeSpec],
    precomp: &TradeEvalPrecomp<P::S>,
    policies: &[FittedBermudanPolicy],
    selected: impl Fn(&FittedBermudanPolicy, usize) -> P::S,
    window: CashflowWindow,
    grid: &[f64],
    states: &[P::S],
    stride: usize,
    nums: &[P::S],
    num_stride: usize,
    n_hi: P::S,
    mut emit: impl FnMut(usize, f64, usize, P::S),
) {
    let win = Window {
        ctx,
        window,
        grid,
        states,
        stride,
        nums,
        num_stride,
        n_hi,
    };
    for (i, (trade, entry)) in trades.iter().zip(&precomp.entries).enumerate() {
        win.trade(trade, entry, &mut |t, d, v| emit(i, t, d, v));
    }
    for pol in policies {
        let mut push = |t, d, v| emit(pol.trade_idx, t, d, v);
        for (j, swap) in pol.ex_swaps.iter().enumerate() {
            let ex = pol.ex_times[j];
            if ex > window.end + time_tol(window.end) {
                continue;
            }
            let mask = selected(pol, j);
            match pol.settlement {
                BermudanSettlement::Physical => win.swap(swap, mask, &mut push),
                BermudanSettlement::CashSettled => {
                    if let Some(pay) = win.payment(ex)
                        && let Some(g) =
                            eval_vanilla_swap_parts(ctx, swap, ex, pay.state, |_, _| None)
                    {
                        let scale = mask * pay.growth;
                        push(ex, g.zi, g.dz * scale);
                        win.cash(&pay, g.value * scale, swap.ccy_idx, &mut push);
                    }
                }
            }
        }
    }
}
