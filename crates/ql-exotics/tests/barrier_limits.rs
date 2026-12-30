use ql_ad::{Dual2, Jet1, Real};
use ql_exotics::{
    BarrierOptionSpec, BarrierType, MonitoringFrequency, OptionType, price_barrier_option,
};
use ql_vol::black_scholes_price;

fn contract<T: Real>(spot: T, strike: T, barrier_type: BarrierType) -> BarrierOptionSpec<T> {
    let down = matches!(barrier_type, BarrierType::DownIn | BarrierType::DownOut);
    BarrierOptionSpec {
        option_type: OptionType::Call,
        barrier_type,
        spot,
        strike,
        barrier: T::from_f64(if down { 80. } else { 120. }),
        rebate: T::zero(),
        rate: T::zero(),
        div_yield: T::zero(),
        vol: T::from_f64(0.2),
        expiry: T::one(),
        monitoring: MonitoringFrequency::Continuous,
    }
}

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 5e-13 * (1. + expected.abs()),
        "{got} vs {expected}"
    );
}

#[test]
fn nonpositive_strikes_keep_cash_exposure_and_stop_the_share_at_the_wall() {
    type D = Dual2<2>;
    for (inside, outside, hit) in [
        (BarrierType::UpIn, BarrierType::UpOut, 0.3296197793852068),
        (
            BarrierType::DownIn,
            BarrierType::DownOut,
            0.2949396909560934,
        ),
    ] {
        for k in [0., -5.] {
            let b = contract(D::variable(100., 0), D::variable(k, 1), inside);
            let out = BarrierOptionSpec {
                barrier_type: outside,
                ..b
            };
            let ki = price_barrier_option(&b);
            let ko = price_barrier_option(&out);
            // At zero carry the share is a martingale stopped at the wall.
            close(ki.val, (b.barrier.val - k) * hit);
            close(ki.d1[1], -hit);
            close(ko.d1[1], hit - 1.);
            close(ko.d2[1][1], 0.);
            close(ki.d2[0][1], -ki.d1[0] / (b.barrier.val - k));
            close(ko.d2[0][1], -ki.d2[0][1]);
            close((ki + ko).val, 100. - k);
            close((ki + ko).d1[0], 1.);
            close((ki + ko).d2[0][0], 0.);
            let put = BarrierOptionSpec {
                option_type: OptionType::Put,
                rebate: D::from_value(3.),
                ..out
            };
            close(price_barrier_option(&put).val, 3. * hit);
        }
    }
}

#[test]
fn no_future_observations_keep_the_initial_status() {
    let monitoring = MonitoringFrequency::Discrete { observations: 0 };
    for spot in [100., 120., 125.] {
        for strike in [-1., 0., 100.] {
            let b = BarrierOptionSpec {
                monitoring,
                rate: 0.03,
                rebate: 3.,
                ..contract(spot, strike, BarrierType::UpIn)
            };
            let out = BarrierOptionSpec {
                barrier_type: BarrierType::UpOut,
                ..b
            };
            let vanilla = black_scholes_price(spot, strike, 0.2, 1., 0.03, 0., true);
            close(
                price_barrier_option(&b),
                if spot < 120. {
                    3. * (-0.03_f64).exp()
                } else {
                    vanilla
                },
            );
            close(
                price_barrier_option(&out),
                if spot < 120. { vanilla } else { 3. },
            );
        }
    }
}

#[test]
fn zero_strike_discrete_rebate_pays_at_first_observation() {
    let b = BarrierOptionSpec {
        monitoring: MonitoringFrequency::Discrete { observations: 4 },
        rate: 0.3,
        rebate: 3.,
        vol: 0.,
        ..contract(100., 0., BarrierType::UpOut)
    };
    close(price_barrier_option(&b), 3. * (-0.3_f64 * 0.75).exp());
    close(
        price_barrier_option(&BarrierOptionSpec {
            vol: 0.,
            rate: 0.01,
            ..b
        }),
        100.,
    );
}

#[test]
fn nested_spot_derivatives_recover_the_vanilla_through_fourth_order() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let s = J::variable(Jet1::variable(Dual2::variable(100., 0)));
    let k = J::from_f64(98.);
    let base = contract(s, k, BarrierType::UpIn);
    let vanilla = black_scholes_price(s, k, base.vol, base.expiry, base.rate, base.div_yield, true);
    for monitoring in [
        MonitoringFrequency::Continuous,
        MonitoringFrequency::Discrete { observations: 12 },
    ] {
        for wall in [98., 120.] {
            let b = BarrierOptionSpec {
                monitoring,
                barrier: J::from_f64(wall),
                ..base
            };
            let price = price_barrier_option(&b)
                + price_barrier_option(&BarrierOptionSpec {
                    barrier_type: BarrierType::UpOut,
                    ..b
                });
            close(price.v.dv.d2[0][0], vanilla.v.dv.d2[0][0]);
            close(price.dv.dv.d2[0][0], vanilla.dv.dv.d2[0][0]);
        }
    }
}

#[test]
fn log_monitoring_correction_survives_a_narrow_physical_width() {
    let spot = 100.;
    let wall = 100.00000000010002;
    let n = 12;
    let w = 1e-12;
    let b = BarrierOptionSpec {
        barrier: wall,
        vol: w,
        monitoring: MonitoringFrequency::Discrete { observations: n },
        ..contract(spot, 0., BarrierType::UpIn)
    };
    let shift = w * (ql_exotics::BGK_BETA / (n as f64).sqrt());
    let a = (((wall - spot) / spot).ln_1p() + shift) / w;
    let adjusted = wall * shift.exp();
    let hit = ql_math::norm_cdf(-a - 0.5 * w) + spot / adjusted * ql_math::norm_cdf(0.5 * w - a);
    close(price_barrier_option(&b), adjusted * hit);
}

#[test]
fn strike_derivatives_resolve_the_short_surviving_strip() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let s = 100.;
    let k = 119.9999999;
    let h = 120.;
    let w = 0.3;
    let k_live = J::variable(Jet1::variable(Dual2::variable(k, 0)));
    let b = BarrierOptionSpec {
        barrier: J::from_f64(h),
        vol: J::from_f64(w),
        ..contract(J::from_f64(s), k_live, BarrierType::UpOut)
    };
    let x = (h / s).ln();
    let c = ((h - k) / k).ln_1p();
    let z = (k / s).ln() / w + w * 0.5;
    let a = 2. * x / w / w;
    let survival = -(-a * c).exp_m1();
    let b1 = -z / w - 1.;
    let density = ql_math::norm_pdf(z) / (w * k);
    let price = price_barrier_option(&b);
    // Twice differentiating in strike gives the killed terminal density.
    close(price.v.v.d2[0][0], density * survival);
    close(
        price.v.dv.d2[0][0],
        density / k * (b1 * survival - a * (1. - survival)),
    );
    close(
        price.dv.dv.d2[0][0],
        density / k / k
            * ((b1 * b1 - b1 - 1. / w / w) * survival
                + ((1. - 2. * b1) * a - a * a) * (1. - survival)),
    );
}

#[test]
fn short_expiry_correction_uses_total_width_before_the_observation_count() {
    let v = 1e161;
    let t = f64::from_bits(1);
    let shifted = ql_exotics::bgk_adjusted_barrier(100., 120., v, t, 16);
    close(
        shifted,
        120. * (ql_exotics::BGK_BETA * v * t.sqrt() / 4.).exp(),
    );
}

#[test]
fn no_observation_rebate_is_discounted_in_cash_units() {
    type D = Dual2<1>;
    for (r, amount) in [(770., 1e300), (-770., 1e-300)] {
        let c = D::from_value;
        let b = BarrierOptionSpec {
            rate: D::variable(r, 0),
            rebate: c(amount),
            monitoring: MonitoringFrequency::Discrete { observations: 0 },
            ..contract(c(100.), c(100.), BarrierType::UpIn)
        };
        let p = price_barrier_option(&b);
        let half = (-r * 0.5).exp();
        let pv = amount * half * half;
        close(p.val / pv, 1.);
        close(p.d1[0] / pv, -1.);
        close(p.d2[0][0] / pv, 1.);
    }
}

#[test]
fn fully_saturated_terminals_retain_opposite_cash_and_share_measures() {
    type D = Dual2<2>;
    let c = D::from_value;
    let s = D::variable(100., 0);
    let k = D::variable(0., 1);
    let p = s / 120.;
    for (kind, expected) in [
        (BarrierType::UpIn, s - k * p + (c(1.) - p) * 2.),
        (BarrierType::UpOut, -k * (c(1.) - p) + p * 2.),
        (BarrierType::DownIn, c(80.) - k),
        (BarrierType::DownOut, s - 80. + 2.),
    ] {
        for t in [1., 1e305] {
            let b = BarrierOptionSpec {
                vol: c(1e305),
                expiry: c(t),
                rebate: c(2.),
                ..contract(s, k, kind)
            };
            let out = price_barrier_option(&b);
            close(out.val, expected.val);
            for i in 0..2 {
                close(out.d1[i], expected.d1[i]);
                for j in 0..2 {
                    close(out.d2[i][j], expected.d2[i][j]);
                }
            }
        }
    }
}

#[test]
fn one_touch_keeps_discounted_cash_and_large_variance_asset_values() {
    use ql_exotics::{
        DigitalAmericanSpec, DigitalAmericanVariant, DigitalPayoffKind,
        price_analytic_digital_american,
    };
    let mut touch = DigitalAmericanSpec {
        option_type: OptionType::Call,
        payoff: DigitalPayoffKind::CashOrNothing(1e300),
        variant: DigitalAmericanVariant::KnockInAtExpiry,
        spot: 100.,
        strike: 120.,
        rate: 770.,
        div_yield: 0.,
        vol: 0.2,
        expiry: 1.,
    };
    let half = (-385_f64).exp();
    close(
        price_analytic_digital_american(&touch).unwrap() / (1e300 * half * half),
        1.,
    );
    touch.rate = 0.;
    touch.vol = 1e305;
    touch.expiry = 1e305;
    touch.payoff = DigitalPayoffKind::AssetOrNothing;
    touch.variant = DigitalAmericanVariant::KnockInAtHit;
    close(price_analytic_digital_american(&touch).unwrap(), 100.);
    touch.option_type = OptionType::Put;
    touch.strike = 80.;
    close(price_analytic_digital_american(&touch).unwrap(), 80.);
}

#[test]
fn an_active_zero_strike_keeps_finite_cash_risk_at_large_negative_rates() {
    type D = Dual2<1>;
    let c = D::from_value;
    let b = BarrierOptionSpec {
        rate: c(-770.),
        ..contract(c(100.), D::variable(0., 0) * 1e-300, BarrierType::UpOut)
    };
    let p = price_barrier_option(&b);
    let half = (385_f64).exp();
    close(p.val, 100.);
    close(p.d1[0] / (1e-300 * half * half), -1.);
    close(p.d2[0][0], 0.);
}
