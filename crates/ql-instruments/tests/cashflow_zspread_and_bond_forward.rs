#![allow(clippy::excessive_precision)]

use ql_ad::{Dual, Dual2, TapeScope};
use ql_curves::{Compounding, FlatForwardCurve, InterestRate, YieldTermStructure};
use ql_instruments::{
    BondForwardSide, DatedBondForward, DatedBondForwardError,
    DatedBondPrice::{Clean, Dirty},
    DatedFixedBond, FixedBondPayments, SwapValuationDates, basis_point_value,
    cashflows_npv_with_z_spread, solve_z_spread,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period, ScheduleBuilder, Thirty360Convention,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} != expected {expected:.16e} (diff {:.3e}, tol {tol:.1e})",
        (actual - expected).abs()
    );
}

#[test]
fn z_spread_and_basis_point_value_match_cpp_quantlib_and_dual2_ift() {
    // Matches C++ QuantLib 2bcbddf [ZSPREAD_BPV] oracle:
    // today = 2024-05-15, settle = 2024-05-17, TARGET, face = 1000, 4.5% 30/360 BondBasis.
    let today = d(2024, 5, 15);
    let settle = d(2024, 5, 17);
    let cal = Arc::new(BitsetCalendar::target());
    let sch = ScheduleBuilder::new(
        d(2023, 11, 15),
        d(2028, 11, 15),
        Period::Months(6),
        Arc::clone(&cal),
    )
    .convention(Bdc::Unadjusted)
    .termination_convention(Bdc::Unadjusted)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();
    let bond_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);
    let cpn_rate = InterestRate::try_new(0.045, bond_dc.clone(), Compounding::Simple).unwrap();
    let bond = DatedFixedBond::from_schedule(
        &sch,
        Period::Months(6),
        cpn_rate,
        1000.0,
        FixedBondPayments {
            calendar: &cal,
            convention: Bdc::Following,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemption_per_100: 100.0,
        },
    )
    .unwrap();

    let curve_dc = DayCounter::Act365Fixed;
    let base = FlatForwardCurve::with_day_counter(today, 0.035, curve_dc.clone());

    let z_cont = bond
        .z_spread(
            settle,
            Clean(98.75),
            &base,
            &curve_dc,
            Compounding::Continuous,
        )
        .unwrap();
    let z_semi = bond
        .z_spread(
            settle,
            Clean(98.75),
            &base,
            &curve_dc,
            Compounding::Compounded(Frequency::Semiannual),
        )
        .unwrap();
    let z_simp = bond
        .z_spread(settle, Clean(98.75), &base, &curve_dc, Compounding::Simple)
        .unwrap();

    close(z_cont, 0.012480707903552254, 1e-13);
    close(z_semi, 0.012740754660808986, 1e-13);
    close(z_simp, 0.014938126366632524, 1e-13);

    // Round-trip clean price recovery across all three compounding conventions.
    for (comp, z) in [
        (Compounding::Continuous, z_cont),
        (Compounding::Compounded(Frequency::Semiannual), z_semi),
        (Compounding::Simple, z_simp),
    ] {
        let recovered = bond
            .clean_price_with_z_spread(settle, &base, &curve_dc, z, comp)
            .unwrap();
        close(recovered, 98.75, 1e-12);
    }

    let dirty_20 = bond
        .dirty_price_with_z_spread(settle, &base, &curve_dc, 0.0020, Compounding::Continuous)
        .unwrap();
    let clean_20 = bond
        .clean_price_with_z_spread(settle, &base, &curve_dc, 0.0020, Compounding::Continuous)
        .unwrap();
    close(dirty_20, 103.14070314869934, 1e-12);
    close(clean_20, 103.11570314869934, 1e-12);

    // Basis-point value and yield-value-of-a-basis-point vs C++ QuantLib.
    let y_semi = InterestRate::try_new(
        0.0475,
        bond_dc.clone(),
        Compounding::Compounded(Frequency::Semiannual),
    )
    .unwrap();
    let y_cont = InterestRate::try_new(0.0475, curve_dc.clone(), Compounding::Continuous).unwrap();
    let y_simp = InterestRate::try_new(0.0475, curve_dc.clone(), Compounding::Simple).unwrap();

    close(
        bond.basis_point_value(settle, &y_semi).unwrap(),
        -0.39802971903693768,
        1e-13,
    );
    close(
        bond.basis_point_value(settle, &y_cont).unwrap(),
        -0.40699364803612664,
        1e-13,
    );
    close(
        bond.basis_point_value(settle, &y_simp).unwrap(),
        -0.39850318395631701,
        1e-13,
    );
    close(
        bond.yield_value_basis_point(settle, &y_semi).unwrap(),
        -2.5117806151922683e-6,
        1e-17,
    );

    // Joint 2-parameter Dual2 IFT check wrt (clean_quote, base_zero_rate) including mixed Hessian!
    for comp in [
        Compounding::Continuous,
        Compounding::Compounded(Frequency::Semiannual),
        Compounding::Simple,
    ] {
        let q_jet = Dual2::<2>::variable(98.75, 0);
        let r_jet = Dual2::<2>::variable(0.035, 1);
        let curve_jet = FlatForwardCurve::with_day_counter(today, r_jet, curve_dc.clone());
        let z_jet = bond
            .z_spread(settle, Clean(q_jet), &curve_jet, &curve_dc, comp)
            .unwrap();

        let eval_f64 = |q: f64, r: f64| {
            let c = FlatForwardCurve::with_day_counter(today, r, curve_dc.clone());
            bond.z_spread(settle, Clean(q), &c, &curve_dc, comp)
                .unwrap()
        };
        let hq = 1e-3;
        let hr = 1e-5;
        let dq_fd = (eval_f64(98.75 + hq, 0.035) - eval_f64(98.75 - hq, 0.035)) / (2.0 * hq);
        let dr_fd = (eval_f64(98.75, 0.035 + hr) - eval_f64(98.75, 0.035 - hr)) / (2.0 * hr);
        let dqq_fd = (eval_f64(98.75 + hq, 0.035) + eval_f64(98.75 - hq, 0.035) - 2.0 * z_jet.val)
            / (hq * hq);
        let drr_fd = (eval_f64(98.75, 0.035 + hr) + eval_f64(98.75, 0.035 - hr) - 2.0 * z_jet.val)
            / (hr * hr);
        let dqr_fd = (eval_f64(98.75 + hq, 0.035 + hr)
            - eval_f64(98.75 + hq, 0.035 - hr)
            - eval_f64(98.75 - hq, 0.035 + hr)
            + eval_f64(98.75 - hq, 0.035 - hr))
            / (4.0 * hq * hr);

        close(z_jet.d1[0], dq_fd, 1e-10);
        close(z_jet.d1[1], dr_fd, 1e-9);
        close(z_jet.d2[0][0], dqq_fd, 1e-8);
        close(z_jet.d2[1][1], drr_fd, 5e-6);
        close(z_jet.d2[0][1], dqr_fd, 1e-8);

        // Reverse-mode TapeVar check for solve_z_spread.
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|t| [t.input(98.75), t.input(0.035)]);
        let curve_tv = FlatForwardCurve::with_day_counter(today, vars[1], curve_dc.clone());
        let z_tv = bond
            .z_spread(settle, Clean(vars[0]), &curve_tv, &curve_dc, comp)
            .unwrap();
        let (val_tv, grad_tv, hess_tv) = guard.stop().unwrap().value_grad_and_hessian(&z_tv, &vars);
        close(val_tv, z_jet.val, 1e-14);
        close(grad_tv[0], z_jet.d1[0], 1e-12);
        close(grad_tv[1], z_jet.d1[1], 1e-12);
        close(hess_tv[0][0], z_jet.d2[0][0], 1e-10);
        close(hess_tv[1][1], z_jet.d2[1][1], 1e-10);
        close(hess_tv[0][1], z_jet.d2[0][1], 1e-10);
    }

    // Also test Dual sensitivity of basis_point_value wrt yield.
    let y_dual = InterestRate::try_new(
        Dual::<1>::variable(0.0475, 0),
        bond_dc.clone(),
        Compounding::Compounded(Frequency::Semiannual),
    )
    .unwrap();
    let bpv_dual = bond.basis_point_value(settle, &y_dual).unwrap();
    let hy = 1e-6;
    let bpv_up = bond
        .basis_point_value(
            settle,
            &InterestRate::try_new(
                0.0475 + hy,
                bond_dc.clone(),
                Compounding::Compounded(Frequency::Semiannual),
            )
            .unwrap(),
        )
        .unwrap();
    let bpv_dn = bond
        .basis_point_value(
            settle,
            &InterestRate::try_new(
                0.0475 - hy,
                bond_dc,
                Compounding::Compounded(Frequency::Semiannual),
            )
            .unwrap(),
        )
        .unwrap();
    close(bpv_dual.d[0], (bpv_up - bpv_dn) / (2.0 * hy), 1e-9);

    // Direct cashflows_npv_with_z_spread + solve_z_spread consistency.
    let raw_flows = bond.cashflows();
    let pv_direct = cashflows_npv_with_z_spread(
        raw_flows,
        &base,
        &curve_dc,
        0.0045,
        Compounding::Continuous,
        SwapValuationDates::at(settle),
    )
    .unwrap();
    let z_direct = solve_z_spread(
        raw_flows,
        pv_direct,
        &base,
        &curve_dc,
        Compounding::Continuous,
        SwapValuationDates::at(settle),
    )
    .unwrap();
    close(z_direct, 0.0045, 1e-14);
    assert!(basis_point_value(&[], &y_cont, settle, settle, false).unwrap() == 0.0);
}

#[test]
fn dated_bond_forward_matches_cpp_quantlib_repo_face_invariance_and_implied_repo_ad() {
    // Matches C++ QuantLib 2bcbddf [BONDFORWARD] oracle (Examples/Repo/Repo.cpp):
    let repo_settle = d(2000, 2, 14);
    let repo_delivery = d(2000, 8, 15);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let bond_dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);
    let repo_dc = DayCounter::Act360;

    for face in [100.0, 100_000.0] {
        let sch = ScheduleBuilder::new(
            d(1995, 9, 15),
            d(2005, 9, 15),
            Period::Months(6),
            Arc::clone(&cal),
        )
        .convention(Bdc::Unadjusted)
        .termination_convention(Bdc::Unadjusted)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();
        let cpn = InterestRate::try_new(0.08, bond_dc.clone(), Compounding::Simple).unwrap();
        let bond = DatedFixedBond::from_schedule(
            &sch,
            Period::Months(6),
            cpn,
            face,
            FixedBondPayments {
                calendar: &cal,
                convention: Bdc::Unadjusted,
                payment_lag_days: 0,
                ex_coupon_days: None,
                redemption_per_100: 100.0,
            },
        )
        .unwrap();

        let ytm = bond
            .yield_from_price(
                repo_settle,
                Clean(89.97693786),
                bond_dc.clone(),
                Compounding::Compounded(Frequency::Semiannual),
            )
            .unwrap();
        let ytm_ir = InterestRate::try_new(
            ytm,
            bond_dc.clone(),
            Compounding::Compounded(Frequency::Semiannual),
        )
        .unwrap();
        // Equivalent continuous rate on bond_dc for FlatForwardCurve:
        let cont_bond = ytm_ir
            .equivalent_rate(Compounding::Continuous, 1.0)
            .unwrap()
            .rate();
        let bond_curve =
            FlatForwardCurve::with_day_counter(repo_settle, cont_bond, bond_dc.clone());

        // Repo curve in Repo.cpp is FlatForward(repoSettle, 0.05, Act360, Simple, Annual),
        // whose discountImpl(t) evaluates 1 / (1 + r * t).
        struct SimpleRateCurve {
            ref_date: Date,
            rate: f64,
        }
        impl YieldTermStructure<f64> for SimpleRateCurve {
            fn reference_date(&self) -> Date {
                self.ref_date
            }
            fn discount_factor(&self, t: f64) -> f64 {
                1.0 / (1.0 + self.rate * t)
            }
            fn zero_rate(&self, t: f64) -> f64 {
                if t == 0.0 {
                    self.rate
                } else {
                    (1.0 + self.rate * t).ln() / t
                }
            }
            fn instantaneous_forward(&self, t: f64) -> f64 {
                self.rate / (1.0 + self.rate * t)
            }
        }
        let repo_curve = SimpleRateCurve {
            ref_date: repo_settle,
            rate: 0.05,
        };
        let inc_curve =
            FlatForwardCurve::with_day_counter(repo_settle, 0.045, DayCounter::Act365Fixed);

        let bfwd =
            DatedBondForward::try_new(bond.clone(), repo_settle, repo_delivery, None).unwrap();

        let same = bfwd
            .price_multi_curve(
                BondForwardSide::Long,
                Dirty(91.5745),
                &bond_curve,
                &bond_dc,
                &repo_curve,
                &repo_dc,
                &repo_curve,
                &repo_dc,
                None,
            )
            .unwrap();
        let scale = face / 100.0;
        close(same.spot_value, 93.288048971110996 * scale, 1e-11 * scale);
        close(same.spot_income, 3.9834024896265596 * scale, 1e-12 * scale);
        close(same.dirty_forward_price, 91.574472912888837, 1e-12);
        close(same.clean_forward_price, 88.241139579555494, 1e-12);
        close(same.npv, -2.6415711821702178e-5 * scale, 1e-12 * scale);

        let multi = bfwd
            .price_multi_curve(
                BondForwardSide::Short,
                Dirty(92.0),
                &bond_curve,
                &bond_dc,
                &repo_curve,
                &repo_dc,
                &inc_curve,
                &DayCounter::Act365Fixed,
                None,
            )
            .unwrap();
        close(multi.spot_income, 3.9852328054818318 * scale, 1e-12 * scale);
        close(multi.dirty_forward_price, 91.572596076505576, 1e-12);
        close(multi.clean_forward_price, 88.239262743172233, 1e-12);
        close(multi.npv, 0.41681000259513112 * scale, 1e-12 * scale);

        // Closed-form Forward::impliedYield with fixed income curve matches Repo.cpp (0.0500005966780237).
        let iy = bfwd
            .implied_yield_with_income(
                Clean(89.97693786),
                Dirty(91.5745),
                &repo_curve,
                &repo_dc,
                repo_dc.clone(),
                Compounding::Simple,
            )
            .unwrap();
        close(iy, 0.0500005966780237, 1e-13);

        // Self-consistent implied_repo_rate solver across Simple, Continuous, and Semiannual:
        // Under Simple rate 0.05 on `repo_dc`, `same.clean_forward_price` was generated by
        // discounting both intermediate coupons and delivery proceeds at Simple 0.05!
        let solved_simple = bfwd
            .implied_repo_rate(
                Clean(89.97693786),
                Clean(same.clean_forward_price),
                repo_dc.clone(),
                Compounding::Simple,
            )
            .unwrap();
        close(solved_simple, 0.05, 1e-13);

        for comp in [
            Compounding::Simple,
            Compounding::Continuous,
            Compounding::Compounded(Frequency::Semiannual),
        ] {
            let target_r = 0.0375;
            let ir = InterestRate::try_new(target_r, repo_dc.clone(), comp).unwrap();
            let v_spot = (89.97693786 + bond.accrued_per_100(repo_settle).unwrap()) * scale;
            let mut inc_pv = 0.0;
            for f in bfwd.intermediate_income_flows() {
                inc_pv += f.amount
                    * ir.discount_factor_between(repo_settle, f.payment_date, None)
                        .unwrap();
            }
            let df_m = ir
                .discount_factor_between(repo_settle, repo_delivery, None)
                .unwrap();
            let fwd_dirty = ((v_spot - inc_pv) / df_m) / scale;
            let recovered = bfwd
                .implied_repo_rate(Clean(89.97693786), Dirty(fwd_dirty), repo_dc.clone(), comp)
                .unwrap();
            close(recovered, target_r, 1e-14);
        }

        // Dual2 IFT sensitivities of implied_repo_rate wrt (spot_clean, forward_clean) vs FD!
        let s_jet = Dual2::<2>::variable(89.97693786, 0);
        let f_jet = Dual2::<2>::variable(same.clean_forward_price, 1);
        let r_jet = bfwd
            .implied_repo_rate(
                Clean(s_jet),
                Clean(f_jet),
                repo_dc.clone(),
                Compounding::Simple,
            )
            .unwrap();

        let eval_repo = |s_q: f64, f_q: f64| {
            bfwd.implied_repo_rate(Clean(s_q), Clean(f_q), repo_dc.clone(), Compounding::Simple)
                .unwrap()
        };
        let h = 1e-3;
        let ds_fd = (eval_repo(89.97693786 + h, same.clean_forward_price)
            - eval_repo(89.97693786 - h, same.clean_forward_price))
            / (2.0 * h);
        let df_fd = (eval_repo(89.97693786, same.clean_forward_price + h)
            - eval_repo(89.97693786, same.clean_forward_price - h))
            / (2.0 * h);
        let dss_fd = (eval_repo(89.97693786 + h, same.clean_forward_price)
            + eval_repo(89.97693786 - h, same.clean_forward_price)
            - 2.0 * r_jet.val)
            / (h * h);
        let dsf_fd = (eval_repo(89.97693786 + h, same.clean_forward_price + h)
            - eval_repo(89.97693786 + h, same.clean_forward_price - h)
            - eval_repo(89.97693786 - h, same.clean_forward_price + h)
            + eval_repo(89.97693786 - h, same.clean_forward_price - h))
            / (4.0 * h * h);

        close(r_jet.d1[0], ds_fd, 1e-10);
        close(r_jet.d1[1], df_fd, 1e-10);
        close(r_jet.d2[0][0], dss_fd, 1e-8);
        close(r_jet.d2[0][1], dsf_fd, 1e-8);
    }

    // Separate underlying_settlement_date > maturity_date & invalid date validation.
    let sch = ScheduleBuilder::new(
        d(2024, 1, 15),
        d(2028, 1, 15),
        Period::Years(1),
        Arc::clone(&cal),
    )
    .try_build()
    .unwrap();
    let bond = DatedFixedBond::from_schedule(
        &sch,
        Period::Years(1),
        InterestRate::try_new(0.05, DayCounter::Act365Fixed, Compounding::Simple).unwrap(),
        100.0,
        FixedBondPayments {
            calendar: &cal,
            convention: Bdc::Unadjusted,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemption_per_100: 100.0,
        },
    )
    .unwrap();
    let bfwd_sep = DatedBondForward::try_new(
        bond.clone(),
        d(2024, 6, 1),
        d(2025, 1, 14),
        Some(d(2025, 1, 16)),
    )
    .unwrap();
    // Since underlying_settlement_date is Jan 16, the Jan 15 coupon detaches and is counted in spot_income!
    assert_eq!(bfwd_sep.intermediate_income_flows().count(), 1);
    assert_eq!(
        DatedBondForward::try_new(bond, d(2025, 6, 1), d(2025, 5, 1), None),
        Err(DatedBondForwardError::InvalidDates)
    );
}

#[test]
fn separate_income_and_repo_curves_do_not_change_the_fair_forward_at_a_new_reporting_date() {
    use ql_instruments::{DatedFixedCoupon, DatedPrincipal};
    let date = |year, month, day| Date::from_ymd(year, month, day).unwrap();
    let v = date(2024, 1, 2);
    let pay = date(2025, 1, 2);
    let end = date(2026, 1, 2);
    let maturity = date(2025, 2, 13);
    let dc = DayCounter::Act365Fixed;
    let rate = InterestRate::try_new(0.1, dc.clone(), Compounding::Simple).unwrap();
    let cp = |a, b| DatedFixedCoupon {
        accrual_start: a,
        accrual_end: b,
        reference_start: a,
        reference_end: b,
        payment_date: b,
        ex_coupon_date: None,
        notional: 100.,
        rate: rate.clone(),
    };
    let underlying = DatedFixedBond::try_new(
        v,
        vec![cp(v, pay), cp(pay, end)],
        vec![DatedPrincipal {
            payment_date: end,
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    let f = DatedBondForward::try_new(underlying, v, maturity, None).unwrap();
    let repo = FlatForwardCurve::new(v.add_days(-12), 0.09);
    let other = FlatForwardCurve::new(v.add_days(-7), -0.03);
    let yrs = |a: Date, b: Date| f64::from(b.days() - a.days()) / 365.;
    let held_income = 100. * 0.1 * yrs(v, pay) * (0.03 * yrs(v, pay)).exp();
    let fair = (100. - held_income) * (0.09 * yrs(v, maturity)).exp();
    close(fair, 99.15641607349615, 3e-14);
    for report in [
        v.add_days(-10),
        v.add_days(-5),
        v,
        date(2024, 7, 2),
        maturity,
    ] {
        let z = f
            .price_from_spot_quote(
                BondForwardSide::Long,
                Dirty(100.),
                Dirty(100.),
                &repo,
                &dc,
                &other,
                &dc,
                Some(report),
            )
            .unwrap();
        let to_report = (-0.09 * yrs(report, v)).exp();
        let discount = (-0.09 * yrs(report, maturity)).exp();
        close(z.spot_value, 100. * to_report, 4e-14);
        close(z.spot_income, held_income * to_report, 5e-14);
        close(z.dirty_forward_price, fair, 6e-14);
        close(
            z.clean_forward_price,
            fair - f.delivery_accrued_per_100(),
            6e-14,
        );
        close(z.npv, (fair - 100.) * discount, 8e-14);
        close(
            f.implied_yield_with_income(
                Dirty(100.),
                Dirty(z.dirty_forward_price),
                &other,
                &dc,
                dc.clone(),
                Compounding::Continuous,
            )
            .unwrap(),
            0.09,
            4e-15,
        );
    }
}

#[test]
fn forward_keeps_ex_detached_income_and_amortization_even_beyond_the_strike_cash_date() {
    use ql_instruments::{DatedFixedCoupon, DatedPrincipal};
    let date = |year, month, day| Date::from_ymd(year, month, day).unwrap();
    let issue = date(2024, 1, 2);
    let v = date(2024, 6, 3);
    let maturity = date(2024, 12, 16);
    let u = date(2024, 12, 18);
    let step = date(2024, 12, 17);
    let pay = date(2024, 12, 19);
    let end = date(2025, 6, 17);
    let dc = DayCounter::Act365Fixed;
    let yrs = |a: Date, b: Date| f64::from(b.days() - a.days()) / 365.;
    let rate = InterestRate::try_new(0.035, dc.clone(), Compounding::Simple).unwrap();
    let c = DatedFixedCoupon {
        accrual_start: issue,
        accrual_end: step,
        reference_start: issue,
        reference_end: step,
        payment_date: pay,
        ex_coupon_date: Some(date(2024, 12, 13)),
        notional: 240.,
        rate,
    };
    let bond = DatedFixedBond::try_new(
        issue,
        vec![c],
        vec![
            DatedPrincipal {
                payment_date: step,
                face_repaid: 90.,
                amount: 92.7,
            },
            DatedPrincipal {
                payment_date: end,
                face_repaid: 150.,
                amount: 150.,
            },
        ],
    )
    .unwrap();
    let f = DatedBondForward::try_new(bond, v, maturity, Some(u)).unwrap();
    assert_eq!(
        f.intermediate_income_flows()
            .map(|z| z.payment_date)
            .collect::<Vec<_>>(),
        [step, pay]
    );
    type J = Dual2<2>;
    let repo = FlatForwardCurve::new(issue, J::variable(-0.02, 0));
    let inc = FlatForwardCurve::new(issue, J::variable(0.035, 1));
    let c = J::from_value;
    let cash = 240. * 0.035 * yrs(issue, step);
    let a1 = 92.7 * (-0.035 * yrs(v, step)).exp();
    let a2 = cash * (-0.035 * yrs(v, pay)).exp();
    let growth = (-0.02 * yrs(v, maturity)).exp();
    let fair = (2.4 * 98.4 - a1 - a2) * growth;
    let di = (a1 * yrs(v, step) + a2 * yrs(v, pay)) * growth;
    for report in [v, step] {
        let x = f
            .price_from_spot_quote(
                BondForwardSide::Short,
                Dirty(c(98.4)),
                Dirty(c(98.4)),
                &repo,
                &dc,
                &inc,
                &dc,
                Some(report),
            )
            .unwrap();
        close(x.forward_value.val, fair, 2e-13);
        close(x.dirty_forward_price.val, fair * 100. / 150., 2e-13);
        close(x.forward_value.d1[0], fair * yrs(v, maturity), 2e-13);
        close(x.forward_value.d1[1], di, 2e-13);
        close(x.forward_value.d2[0][1], di * yrs(v, maturity), 2e-13);
        close(
            x.npv.val,
            (98.4 * 1.5 - fair) * (0.02 * yrs(report, maturity)).exp(),
            2e-13,
        );
    }
}

#[test]
fn cashflows_npv_with_z_spread_rolls_back_arena_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let ref_date = d(2025, 1, 15);
    let dc = DayCounter::Act365Fixed;
    let guard = TapeScope::guard();
    let (r, z_bad) = TapeScope::with_active(|t| (t.input(0.03), t.input(-2.0)));
    let before = TapeScope::with_active(|t| t.len());
    let curve = FlatForwardCurve::with_day_counter(ref_date, r, dc.clone());
    let flows = vec![
        ql_instruments::YieldCashflow {
            payment_date: d(2026, 1, 15),
            amount: TapeVar::from_f64(5.0),
            coupon: None,
        },
        ql_instruments::YieldCashflow {
            payment_date: d(2027, 1, 15),
            amount: TapeVar::from_f64(105.0),
            coupon: None,
        },
    ];
    // Simple compounding at z = -2.0 hits the 1 + z*t <= 0 pole mid-loop.
    let res = ql_instruments::cashflows_npv_with_z_spread(
        &flows,
        &curve,
        &dc,
        z_bad,
        Compounding::Simple,
        ql_curves::SwapValuationDates::at(ref_date),
    );
    assert!(res.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
