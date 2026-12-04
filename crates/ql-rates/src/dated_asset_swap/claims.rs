use super::*;

pub(super) fn entitled(d: SwapValuationDates, pay: Date, ex: Option<Date>) -> bool {
    d.entitled(pay) && ex.is_none_or(|x| x > d.settlement)
}
struct Receipt {
    pay: Date,
    ex: Option<Date>,
    principal: bool,
    row: usize,
}
pub(super) struct BondClaims {
    early: bool,
    final_face: f64,
    terminal: Vec<usize>,
    receipts: Vec<Receipt>,
}
impl BondClaims {
    pub(super) fn new(
        s: &ProjectedAssetSwap,
        rows: Vec<BondIncomeDate>,
    ) -> Result<Self, DatedAssetSwapError> {
        use DatedAssetSwapError::InvalidTerms;
        let maturity = rows
            .iter()
            .filter_map(|x| {
                matches!(x.kind, BondIncomeKind::Principal { .. }).then_some(x.payment_date)
            })
            .max()
            .ok_or(InvalidTerms)?;
        let mut boundary = maturity;
        let (mut receipts, mut terminal, mut final_face) = (Vec::new(), Vec::new(), 0.);
        for (row, data) in rows.into_iter().enumerate() {
            let pay = data.payment_date;
            let (principal, ex) = match data.kind {
                BondIncomeKind::Coupon {
                    accrual_end,
                    ex_coupon_date,
                } => {
                    if ex_coupon_date.is_some_and(|e| e > pay) {
                        return Err(InvalidTerms);
                    }
                    boundary = boundary.max(accrual_end).max(pay);
                    if s.income == AssetSwapIncome::BondHolder
                        && ex_coupon_date.is_some_and(|e| e <= s.upfront)
                    {
                        continue;
                    }
                    (false, ex_coupon_date)
                }
                BondIncomeKind::Principal { face_repaid } => {
                    if !face_repaid.is_finite() || face_repaid <= 0. {
                        return Err(InvalidTerms);
                    }
                    if pay == maturity {
                        terminal.push(row);
                        final_face += face_repaid;
                        continue;
                    }
                    (true, None)
                }
            };
            if pay > s.upfront && pay <= s.contractual_end {
                receipts.push(Receipt {
                    pay,
                    ex,
                    principal,
                    row,
                });
            }
        }
        if s.contractual_end > boundary || !final_face.is_finite() {
            return Err(InvalidTerms);
        }
        receipts.sort_by_key(|r| (r.pay, r.principal));
        Ok(Self {
            early: s.contractual_end < maturity,
            final_face,
            receipts,
            terminal,
        })
    }
    pub(super) fn remaining_face<T: Real, S: BondIncomeSource<T>>(
        &self,
        swap: &ProjectedAssetSwap,
        source: &S,
    ) -> Result<f64, ProjectedAssetSwapError<S::Error>> {
        let n = if self.early {
            source
                .outstanding_face(swap.contractual_end)
                .map_err(Source)?
        } else {
            self.final_face
        };
        if !n.is_finite() || n <= 0. {
            return Err(DatedAssetSwapError::InvalidTerms.into());
        }
        Ok(n)
    }
    pub(super) fn redemption<T: Real, S: BondIncomeSource<T>>(
        &self,
        source: &mut S,
    ) -> Result<Amount<T>, ProjectedAssetSwapError<S::Error>> {
        let mut total = Amount::zero();
        for &i in &self.terminal {
            total = total + Amount::of(source.cash_at(i).map_err(Source)?.amount);
        }
        if !total.finite() {
            return Err(DatedAssetSwapError::InvalidValue.into());
        }
        Ok(total)
    }
    pub(super) fn mark<T: Real, S: BondIncomeSource<T>>(
        &self,
        swap: &ProjectedAssetSwap,
        source: &mut S,
        remaining: f64,
        dates: Option<SwapValuationDates>,
    ) -> Result<Vec<AssetSwapBondCash<T>>, ProjectedAssetSwapError<S::Error>> {
        let mut cash = Vec::with_capacity(self.receipts.len() + usize::from(self.early));
        for r in &self.receipts {
            if dates.is_some_and(|d| !entitled(d, r.pay, r.ex)) {
                continue;
            }
            let m = source.cash_at(r.row).map_err(Source)?;
            if !m.amount.all_lanes_finite() || !m.coupon_bps.all_lanes_finite() {
                return Err(DatedAssetSwapError::InvalidValue.into());
            }
            cash.push(AssetSwapBondCash {
                payment_date: r.pay,
                ex_coupon_date: r.ex,
                amount: m.amount,
                coupon_bps: if !r.principal {
                    m.coupon_bps
                } else {
                    T::zero()
                },
            });
        }
        if self.early && dates.is_none_or(|d| d.entitled(swap.end)) {
            let p = source
                .accrued_per_100(swap.contractual_end)
                .map_err(Source)?;
            let amount = times_face(p, remaining);
            if !amount.all_lanes_finite() {
                return Err(DatedAssetSwapError::InvalidValue.into());
            }
            if amount.val() != 0. || amount.has_nonzero_derivative_lanes() {
                cash.push(AssetSwapBondCash {
                    payment_date: swap.end,
                    ex_coupon_date: None,
                    amount,
                    coupon_bps: T::zero(),
                });
            }
        }
        Ok(cash)
    }
}
