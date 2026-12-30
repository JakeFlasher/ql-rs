use super::{
    Wide, corridor_cell_log_survival, single_cell_log_survival, wide_exp_neg, wide_neg_expm1_neg,
    wide_pi, wide_sin_pi_clearance,
};
use crate::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p, scaled_sqrt};

const GL16_X: [f64; 16] = [
    -9.894_009_349_916_499e-1,
    -9.445_750_230_732_326e-1,
    -8.656_312_023_878_318e-1,
    -7.554_044_083_550_03e-1,
    -6.178_762_444_026_438e-1,
    -4.580_167_776_572_273_7e-1,
    -2.816_035_507_792_589e-1,
    -9.501_250_983_763_744e-2,
    9.501_250_983_763_744e-2,
    2.816_035_507_792_589e-1,
    4.580_167_776_572_273_7e-1,
    6.178_762_444_026_438e-1,
    7.554_044_083_550_03e-1,
    8.656_312_023_878_318e-1,
    9.445_750_230_732_326e-1,
    9.894_009_349_916_499e-1,
];

const GL16_W: [f64; 16] = [
    2.715_245_941_175_417_6e-2,
    6.225_352_393_864_745_6e-2,
    9.515_851_168_249_26e-2,
    1.246_289_712_555_340_7e-1,
    1.495_959_888_165_767e-1,
    1.691_565_193_950_026_5e-1,
    1.826_034_150_449_236_4e-1,
    1.894_506_104_550_686_4e-1,
    1.894_506_104_550_686_4e-1,
    1.826_034_150_449_236_4e-1,
    1.691_565_193_950_026_5e-1,
    1.495_959_888_165_767e-1,
    1.246_289_712_555_340_7e-1,
    9.515_851_168_249_26e-2,
    6.225_352_393_864_745_6e-2,
    2.715_245_941_175_417_6e-2,
];

#[inline]
fn wide_abs(x: Wide) -> Wide {
    if x.hi < 0.0 { -x } else { x }
}

#[inline]
fn wide_neg_expm1(x: Wide) -> Wide {
    if x.hi < 0.0 && x.exp2 > 13 {
        Wide::from_f64(1.0)
    } else {
        -scaled_exp_m1(x)
    }
}

/// Evaluates `atan(x)` for `x >= 0` in 106-bit `Wide`, preserving subnormal `x`.
fn wide_atan_pos(x: Wide) -> Wide {
    if x.is_zero() || x.hi <= 0.0 {
        return Wide::ZERO;
    }
    if x.exp2 < -60 {
        return x;
    }
    let one = Wide::from_f64(1.0);
    if (x - one).hi > 0.0 {
        return wide_pi() * 0.5 - wide_atan_pos(one / x);
    }
    let y1 = x / (one + scaled_sqrt(one + x * x));
    let y = y1 / (one + scaled_sqrt(one + y1 * y1));
    let y2 = y * y;
    let mut sum = y;
    let mut pw = y;
    for k in 1_u32..=28 {
        pw = -(pw * y2);
        let term = pw / f64::from(2 * k + 1);
        sum = sum + term;
        if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
            break;
        }
    }
    sum * 4.0
}

/// Evaluates `(sin(x), cos(x))` in 106-bit `Wide`, preserving tiny `|x|`.
fn wide_sin_cos(x: Wide) -> (Wide, Wide) {
    let one = Wide::from_f64(1.0);
    if x.is_zero() || x.exp2 < -60 {
        return (x, one);
    }
    let half_pi = wide_pi() * 0.5;
    let q = (x / half_pi).to_f64().round() as i64;
    let r = x - half_pi * (q as f64);
    let r2 = r * r;

    let mut s = r;
    let mut ts = r;
    for k in 1_u32..=16 {
        ts = -(ts * r2) / (f64::from(2 * k) * f64::from(2 * k + 1));
        s = s + ts;
        if ts.is_zero() || ts.exp2 < s.exp2.saturating_sub(115) {
            break;
        }
    }
    let mut c = one;
    let mut tc = one;
    for k in 1_u32..=16 {
        tc = -(tc * r2) / (f64::from(2 * k - 1) * f64::from(2 * k));
        c = c + tc;
        if tc.is_zero() || tc.exp2 < c.exp2.saturating_sub(115) {
            break;
        }
    }
    match q.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

#[inline]
fn wide_wrap_pi(x: Wide) -> Wide {
    let pi = wide_pi();
    let tau = pi * 2.0;
    let k = (x / tau).to_f64().round();
    let mut r = x - tau * k;
    if (r - pi).hi >= 0.0 {
        r = r - tau;
    } else if (r + pi).hi < 0.0 {
        r = r + tau;
    }
    r
}

/// Exact Olver uniform asymptotic polynomials `U_k(p) / p^k = sum_j c_j p^{2j}` (DLMF 10.41.10).
const OLVER_U_COEFFS: [&[f64]; 8] = [
    &[0.125, -0.208_333_333_333_333_34],
    &[
        0.070_312_5,
        -0.401_041_666_666_666_7,
        0.334_201_388_888_888_9,
    ],
    &[
        0.073_242_187_5,
        -0.891_210_937_5,
        1.846_462_673_611_111_2,
        -1.025_812_596_450_617_3,
    ],
    &[
        0.112_152_099_609_375,
        -2.364_086_914_062_5,
        8.789_123_535_156_25,
        -11.207_002_616_222_994,
        4.669_584_423_426_247,
    ],
    &[
        0.227_108_001_708_984_38,
        -7.368_794_359_479_632,
        42.534_998_745_388_46,
        -91.818_241_543_240_02,
        84.636_217_674_600_73,
        -28.212_072_558_200_244,
    ],
    &[
        0.572_501_420_974_731_4,
        -26.491_430_486_951_554,
        218.190_511_744_211_6,
        -699.579_627_376_132_5,
        1_059.990_452_527_999_9,
        -765.252_468_141_181_7,
        212.570_130_039_217_13,
    ],
    &[
        1.727_727_502_584_457_4,
        -108.090_919_788_394_66,
        1_200.902_913_216_352_5,
        -5_305.646_978_613_403,
        11_655.393_336_864_534,
        -13_586.550_006_434_138,
        8_061.722_181_737_309,
        -1_919.457_662_318_407,
    ],
    &[
        6.074_042_001_273_483,
        -493.915_304_773_088,
        7_109.514_302_489_364,
        -41_192.654_968_897_55,
        122_200.464_983_017_46,
        -203_400.177_280_415_55,
        192_547.001_232_531_53,
        -96_980.598_388_637_52,
        20_204.291_330_966_15,
    ],
];

#[inline]
fn olver_bessel_series(nu: f64, z: f64) -> f64 {
    let r = nu.hypot(z);
    let p = nu / r;
    let p2 = p * p;
    let inv_r = 1.0 / r;
    let mut pw = inv_r;
    let mut sum = 1.0;
    for coeffs in OLVER_U_COEFFS {
        let mut val = 0.0;
        for &c in coeffs.iter().rev() {
            val = val * p2 + c;
        }
        sum += val * pw;
        pw *= inv_r;
    }
    sum
}

/// Evaluates `z * (sqrt(1 + t^2) - 1 - t * asinh(t))` with `t = nu / z` in 106-bit `Wide`.
fn wide_olvers_g(nu: Wide, z: Wide) -> Wide {
    let one = Wide::from_f64(1.0);
    let t = nu / z;
    if (t - Wide::from_f64(0.25)).hi <= 0.0 {
        let t2 = t * t;
        let mut sum = Wide::ZERO;
        let mut coeff = one;
        let mut pw = t2;
        for k in 0_u32..40 {
            let kf = f64::from(k);
            let term = (coeff * pw) / ((2.0 * kf + 1.0) * (2.0 * kf + 2.0));
            sum = if k.is_multiple_of(2) {
                sum - term
            } else {
                sum + term
            };
            if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
                break;
            }
            coeff = coeff * (2.0 * kf + 1.0) / (2.0 * kf + 2.0);
            pw = pw * t2;
        }
        z * sum
    } else {
        let r = scaled_sqrt(nu * nu + z * z);
        let asinh_t = scaled_ln(t + scaled_sqrt(one + t * t));
        (nu * nu) / (r + z) - nu * asinh_t
    }
}

fn push_boundary_layer_knots(cands: &mut [f64], len: &mut usize, lam: f64, center: f64, hi: f64) {
    if !lam.is_finite() || lam <= 0.0 {
        return;
    }
    let mut push = |v: f64| {
        if *len < cands.len() && v.is_finite() && v > 0.0 && v < hi {
            cands[*len] = v;
            *len += 1;
        }
    };
    if center > 0.0 {
        push((1.0 / lam).min(0.5 * center));
    }
    for mult in [0.5, 2.0, 6.0, 18.0, 40.0] {
        push(mult / lam);
    }
}

fn build_sorted_knots(cands: &mut [f64], len: usize, out: &mut [f64]) -> usize {
    cands[..len].sort_by(f64::total_cmp);
    out[0] = 0.0;
    let mut nk = 1_usize;
    for &c in &cands[..len] {
        if nk < out.len() && c.is_finite() && c > out[nk - 1] {
            out[nk] = c;
            nk += 1;
        }
    }
    nk
}

// Integrate exp(−(w−center)²/2) times positive bridge factors on w > 0.
// Keep quadrature nodes within nine normal deviations of the peak. For
// remote peaks, center ± 9 can round to the same floating-point number.
fn crossing_integral(center: Wide, rates: &[Wide]) -> Wide {
    let shifted = center.to_f64() > 9.;
    let peak = if shifted { Wide::from_f64(9.) } else { center };
    let z = peak.to_f64();
    let mut cands = [0.; 20];
    cands[..4].copy_from_slice(&[z - 3., z, z + 3., z + 9.]);
    let mut nc = 4;
    for rate in rates {
        push_boundary_layer_knots(&mut cands, &mut nc, rate.to_f64(), z, z + 9.);
    }
    let mut knots = [0.; 21];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);
    let mut sum = Wide::ZERO;
    for pair in knots[..nk].windows(2) {
        let half = 0.5 * (pair[1] - pair[0]);
        let mid = 0.5 * (pair[1] + pair[0]);
        for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
            let node = Wide::from_f64(mid + half * xi);
            let dz = node - peak;
            let w = if shifted { center + dz } else { node };
            let mut integrand = wide_exp_neg(dz * dz * 0.5);
            for &rate in rates {
                integrand = integrand * wide_neg_expm1_neg(rate * w);
            }
            sum = sum + integrand * (half * wi);
        }
    }
    sum
}

/// Exact log-survival for a pinned standard Brownian bridge above the two-segment
/// concave lower boundary `-min((1-t)*h0_a + t*h0_b, (1-t)*h1_a + t*h1_b)` when the
/// two clearance lines cross at interior `t* in (0, 1)` (Wang & Pötzelberger 1997).
fn crossing_collinear_log_survival(h0_a: Wide, h1_a: Wide, h0_b: Wide, h1_b: Wide) -> Wide {
    let one = Wide::from_f64(1.0);
    let da = h0_a - h1_a;
    let db = h0_b - h1_b;
    let abs_da = wide_abs(da);
    let abs_db = wide_abs(db);
    let denom = abs_da + abs_db;
    let ts = abs_da / denom;
    let one_m_ts = abs_db / denom;
    let hs = one_m_ts * h0_a + ts * h0_b;
    let sig_s = scaled_sqrt(ts * one_m_ts);
    let ma = if da.hi <= 0. { h0_a } else { h1_a };
    let mb = if db.hi <= 0. { h0_b } else { h1_b };
    let al_sig = (ma * 2.0) * sig_s / ts;
    let be_sig = (mb * 2.0) * sig_s / one_m_ts;
    let z0_w = hs / sig_s;
    let z0 = z0_w.to_f64();
    let al_sig_f = al_sig.to_f64();

    let tau = wide_pi() * 2.0;
    let inv_sqrt_2pi = one / scaled_sqrt(tau);

    let p_surv = crossing_integral(z0_w, &[al_sig, be_sig]) * inv_sqrt_2pi;

    if (p_surv - Wide::from_f64(0.5)).hi <= 0. {
        if p_surv.is_zero() || p_surv.hi <= 0. {
            return Wide::from_f64(-1.0e100);
        }
        return scaled_ln(p_surv);
    }

    // Cancellation-free rare-hit dual: P_hit = Phi(-z0) + I(alpha) + (I(beta) - I(alpha + beta)),
    // where I(lam) = exp(-lam*hs + 0.5*(lam*sig_s)^2) * Phi(z0 - lam*sig_s).
    let exp_neg_half_z02 = scaled_exp(-z0_w * z0_w * 0.5);
    let phi_neg_z0 =
        inv_sqrt_2pi * exp_neg_half_z02 * Wide::from_f64(crate::normal_mills_ratio(z0));

    let eval_i = |d_sig: Wide| -> Wide {
        let z_shift = z0_w - d_sig;
        let zf = z_shift.to_f64();
        if zf <= 0.0 {
            inv_sqrt_2pi * exp_neg_half_z02 * Wide::from_f64(crate::normal_mills_ratio(-zf))
        } else {
            let expo = scaled_exp(d_sig * (d_sig * 0.5 - z0_w));
            let tail =
                inv_sqrt_2pi * exp_neg_half_z02 * Wide::from_f64(crate::normal_mills_ratio(zf));
            let diff = expo - tail;
            if diff.hi > 0. { diff } else { Wide::ZERO }
        }
    };

    let i_alpha = eval_i(al_sig);
    let z_beta_w = z0_w - be_sig;
    let z_beta_f = z_beta_w.to_f64();
    let i_beta_drop = if z_beta_f <= 0.0 {
        inv_sqrt_2pi * exp_neg_half_z02 * crate::scaled_normal_mills_drop(-z_beta_f, al_sig_f)
    } else {
        let pref = scaled_exp(be_sig * (be_sig * 0.5 - z0_w)) * inv_sqrt_2pi;
        pref * crossing_integral(z_beta_w, &[al_sig])
    };

    let p_hit = phi_neg_z0 + i_alpha + i_beta_drop;
    if (p_hit - one).hi >= 0. {
        Wide::from_f64(-1.0e100)
    } else {
        scaled_ln_1p(-p_hit)
    }
}

/// Fourier–Bessel eigenfunction dual for the 2D planar wedge (`z <= 1.5` or `z * beta^2 <= pi`),
/// using the positive power series for moderate `(nu, z)` and Olver's uniform asymptotic expansion
/// in 106-bit `Wide` exponents for large `nu` / narrow-wedge (`rho_eff -> -1`) regimes.
fn wedge_bessel_log_survival(
    z_w: Wide,
    beta_w: Wide,
    th0_w: Wide,
    phi0_w: Wide,
    th1_w: Wide,
    phi1_w: Wide,
) -> Wide {
    if z_w.is_zero() || z_w.hi <= 0.0 {
        return Wide::from_f64(-1.0e100);
    }
    let pi_w = wide_pi();
    let nu1_w = pi_w / beta_w;
    let nu1_f = nu1_w.to_f64();
    let z_f = z_w.to_f64();
    let dth_w = wide_abs(th1_w - th0_w);

    let s0_1 = wide_sin_pi_clearance(th0_w, phi0_w, beta_w, 1);
    let s1_1 = wide_sin_pi_clearance(th1_w, phi1_w, beta_w, 1);
    if s0_1.is_zero() || s1_1.is_zero() {
        return Wide::from_f64(-1.0e100);
    }

    if nu1_f >= 28.0 || (nu1_f >= 18.0 && z_f >= 80.0) {
        // Olver uniform asymptotic expansion for I_nu(z) with 106-bit Wide exponents.
        let r1_nz = scaled_sqrt(nu1_w * nu1_w + z_w * z_w);
        let zg1 = wide_olvers_g(nu1_w, z_w);
        let (sin_half_dth, _) = wide_sin_cos(dth_w * 0.5);
        let z_one_m_cos = z_w * sin_half_dth * sin_half_dth * 2.0;
        let log_lead =
            scaled_ln((pi_w * 8.0) / (beta_w * beta_w * r1_nz)) * 0.5 + zg1 + z_one_m_cos;

        let s_olv1 = Wide::from_f64(olver_bessel_series(nu1_f, z_f));
        let mut rel_sum = s0_1 * s1_1 * s_olv1;
        for n in 2_u32..=48 {
            let nf = f64::from(n);
            let nun_w = nu1_w * nf;
            let d_zg = wide_olvers_g(nun_w, z_w) - zg1;
            if d_zg.hi < 0.0 && d_zg.to_f64() < -120.0 {
                break;
            }
            let rn_nz = scaled_sqrt(nun_w * nun_w + z_w * z_w);
            let ratio_r = scaled_sqrt(r1_nz / rn_nz);
            let s_olvn = Wide::from_f64(olver_bessel_series(nun_w.to_f64(), z_f));
            let radial = ratio_r * wide_exp_neg(-d_zg) * s_olvn;
            let s0_n = wide_sin_pi_clearance(th0_w, phi0_w, beta_w, n);
            let s1_n = wide_sin_pi_clearance(th1_w, phi1_w, beta_w, n);
            rel_sum = rel_sum + radial * s0_n * s1_n;
            let bound = radial * s0_1 * s1_1 * (nf * nf);
            if n >= 6 && !rel_sum.is_zero() && bound.exp2 < rel_sum.exp2.saturating_sub(110) {
                break;
            }
        }
        if rel_sum.is_zero() || rel_sum.hi <= 0.0 {
            return Wide::from_f64(-1.0e100);
        }
        return log_lead + scaled_ln(rel_sum);
    }

    // Positive power-series evaluator for moderate (nu, z).
    let half_z_w = z_w * 0.5;
    let log_half_z_w = scaled_ln(half_z_w);
    let lgamma1 = crate::lgamma_f64(nu1_f + 1.0);
    let (_, cos_dth_w) = wide_sin_cos(dth_w);
    let log_lead_1 = log_half_z_w * nu1_w - Wide::from_f64(lgamma1) - z_w * cos_dth_w;

    let z2_4 = 0.25 * z_f * z_f;
    let bessel_series = |nu: f64| -> f64 {
        if z2_4 == 0.0 {
            return 1.0;
        }
        let mut term = 1.0;
        let mut sum = 1.0;
        for m in 1_u32..=220 {
            let mf = f64::from(m);
            term *= z2_4 / (mf * (nu + mf));
            sum += term;
            if term <= sum * 1e-17 {
                break;
            }
        }
        sum
    };

    let mut rel_sum = s0_1 * s1_1 * bessel_series(nu1_f);
    let log_half_z_f = log_half_z_w.to_f64();
    for n in 2_u32..=96 {
        let nf = f64::from(n);
        let nu = nf * nu1_f;
        let d_log = (nu - nu1_f) * log_half_z_f - (crate::lgamma_f64(nu + 1.0) - lgamma1);
        if d_log < -100.0 {
            break;
        }
        let radial = Wide::from_f64(d_log.exp() * bessel_series(nu));
        let s0_n = wide_sin_pi_clearance(th0_w, phi0_w, beta_w, n);
        let s1_n = wide_sin_pi_clearance(th1_w, phi1_w, beta_w, n);
        rel_sum = rel_sum + radial * s0_n * s1_n;
        let bound = radial * s0_1 * s1_1 * (nf * nf);
        if n >= 6 && !rel_sum.is_zero() && bound.exp2 < rel_sum.exp2.saturating_sub(62) {
            break;
        }
    }
    if rel_sum.is_zero() || rel_sum.hi <= 0.0 {
        return Wide::from_f64(-1.0e100);
    }
    scaled_ln((pi_w * 4.0) / beta_w) + log_lead_1 + scaled_ln(rel_sum)
}

fn push_u_knee_knots(cands: &mut [f64], len: &mut usize, u_knee: f64, u_max: f64) {
    if !u_knee.is_finite() || u_knee <= 0.0 || u_knee >= u_max {
        return;
    }
    let cap = cands.len();
    for v in [u_knee * 0.25, u_knee, u_knee * 4.0] {
        if *len < cap && v.is_finite() && v > 0.0 && v < u_max {
            cands[*len] = v;
            *len += 1;
        }
    }
    let mut cur = u_knee * 4.0;
    while cur * 8.0 < 0.2 && *len + 8 < cap {
        cur *= 8.0;
        if cur.is_finite() && cur > 0.0 && cur < u_max {
            cands[*len] = cur;
            *len += 1;
        }
    }
}

/// Integrates a Sommerfeld diffraction kernel over sorted `u`-panels using 16-point
/// Gauss–Legendre quadrature, passing `(half * wi * u * exp(-u^2), tanh(q * asinh(u / sqrt(2z))))`
/// to `eval` in fixed panel/node order.
#[inline]
fn integrate_sommerfeld_gl16(
    knots: &[f64],
    q_f: f64,
    inv_sqrt2z: f64,
    mut eval: impl FnMut(f64, f64) -> f64,
) -> f64 {
    let mut acc = 0.0;
    for w in knots.windows(2) {
        let half = 0.5 * (w[1] - w[0]);
        let mid = 0.5 * (w[1] + w[0]);
        for (&xi, &wi) in GL16_X.iter().zip(&GL16_W) {
            let u = mid + half * xi;
            let th = (q_f * (u * inv_sqrt2z).asinh()).tanh();
            acc += eval(half * wi * u * (-u * u).exp(), th);
        }
    }
    acc
}

/// Evaluates the smooth integration-by-parts Sommerfeld diffraction integral
/// `J(delta) = (2/pi) \int_0^\infty u exp(-u^2) atan(tan(delta/2) / tanh(q asinh(u/sqrt(2z)))) du`
/// in `Wide`, preserving subnormal `delta` via its exact linear limit.
fn wedge_ibp_j_wide(z_f: f64, q_f: f64, delta_w: Wide) -> Wide {
    if delta_w.is_zero() {
        return Wide::ZERO;
    }
    let pi_w = wide_pi();
    let ad_w = wide_abs(delta_w);
    let sgn = if delta_w.hi > 0.0 { 1.0 } else { -1.0 };
    let sqrt2z = (2.0 * z_f).sqrt();
    let inv_sqrt2z = 1.0 / sqrt2z;
    let ad_f = ad_w.to_f64();

    if ad_f * sqrt2z / q_f < 1e-12 {
        let knots = [0.0_f64, 0.2, 0.7, 1.5, 3.0, 5.0, 7.0];
        let acc = integrate_sommerfeld_gl16(&knots, q_f, inv_sqrt2z, |wu, th| wu / th);
        return (ad_w * (sgn * acc)) / pi_w;
    }

    let u_max = 7.0_f64;
    let t = (0.5 * ad_f).tan();
    let mut cands = [0.0_f64; 32];
    let mut nc = 0_usize;
    for v in [0.2, 0.7, 1.5, 3.0, 5.0, u_max] {
        cands[nc] = v;
        nc += 1;
    }
    if t < 0.999_999 {
        let u_knee = sqrt2z * (t.atanh() / q_f).sinh();
        push_u_knee_knots(&mut cands, &mut nc, u_knee, u_max);
    }
    let mut knots = [0.0_f64; 33];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);
    let acc = integrate_sommerfeld_gl16(&knots[..nk], q_f, inv_sqrt2z, |wu, th| wu * t.atan2(th));
    Wide::from_f64(sgn * 2.0 * acc) / pi_w
}

/// Evaluates `I_diff(q*(alpha0 + eta)) - I_diff(q*(alpha0 - eta))` smoothly for a single channel
/// whose endpoints do not cross `delta = 0 (mod 2*pi)`, factoring out `sin(q * eta)` in `Wide`.
fn wedge_ibp_single_channel_diff(
    z_f: f64,
    q_f: f64,
    a_center: Wide,
    b_half: Wide,
    sin_2b_w: Wide,
) -> Wide {
    let (s_ap, c_ap) = wide_sin_cos(a_center + b_half);
    let (s_am, c_am) = wide_sin_cos(a_center - b_half);
    let d0 = (s_ap * s_am).to_f64();
    let c0 = (c_ap * c_am).to_f64();
    let sqrt2z = (2.0 * z_f).sqrt();
    let inv_sqrt2z = 1.0 / sqrt2z;
    let u_max = 7.0_f64;

    let mut cands = [0.0_f64; 32];
    let mut nc = 0_usize;
    for v in [0.2, 0.7, 1.5, 3.0, 5.0, u_max] {
        cands[nc] = v;
        nc += 1;
    }
    if c0 > 1e-30 && d0 > 0.0 {
        let tk = (d0 / c0).sqrt();
        if tk > 0.0 && tk < 0.999_999 {
            let uk = sqrt2z * (tk.atanh() / q_f).sinh();
            push_u_knee_knots(&mut cands, &mut nc, uk, u_max);
        }
    }
    let mut knots = [0.0_f64; 33];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);

    let sin_2b_f = sin_2b_w.to_f64();
    let linear = sin_2b_f.abs() < 1e-10 * d0.abs();
    let acc = integrate_sommerfeld_gl16(&knots[..nk], q_f, inv_sqrt2z, |wu, th| {
        let den = th * th * c0 + d0;
        let f = if linear {
            th / den
        } else {
            (th * sin_2b_f).atan2(den)
        };
        wu * f
    });
    let factor = Wide::from_f64(-2.0) / wide_pi();
    if linear {
        factor * sin_2b_w * acc
    } else {
        factor * acc
    }
}

/// Evaluates the combined 4-term Sommerfeld diffraction survival contribution
/// `(I_diff(q*(pi+sth)) - I_diff(q*(pi+dth))) + (I_diff(q*(pi-sth)) - I_diff(q*(pi-dth)))`
/// when neither channel straddles a shadow boundary, explicitly factoring `sin(q*th0)*sin(q*th1)`
/// in `Wide` so simultaneously tiny endpoint clearances never cancel.
#[allow(clippy::too_many_arguments)]
fn wedge_ibp_combined_4term(
    z_f: f64,
    q_f: f64,
    sin_qpi: f64,
    sin_qth0_w: Wide,
    prod_w: Wide,
    d0_1: f64,
    c0_1: f64,
    d0_2: f64,
    c0_2: f64,
) -> Wide {
    if sin_qpi == 0.0 || prod_w.is_zero() {
        return Wide::ZERO;
    }
    let sqrt2z = (2.0 * z_f).sqrt();
    let inv_sqrt2z = 1.0 / sqrt2z;
    let u_max = 7.0_f64;

    let mut cands = [0.0_f64; 40];
    let mut nc = 0_usize;
    for v in [0.2, 0.7, 1.5, 3.0, 5.0, u_max] {
        cands[nc] = v;
        nc += 1;
    }
    for (d0, c0) in [(d0_1, c0_1), (d0_2, c0_2)] {
        if c0 > 1e-30 && d0 > 0.0 {
            let tk = (d0 / c0).sqrt();
            if tk > 0.0 && tk < 0.999_999 {
                let uk = sqrt2z * (tk.atanh() / q_f).sinh();
                push_u_knee_knots(&mut cands, &mut nc, uk, u_max);
            }
        }
    }
    let mut knots = [0.0_f64; 41];
    let nk = build_sorted_knots(&mut cands, nc, &mut knots);

    let prod_f = prod_w.to_f64();
    let sin_2b_f = sin_qth0_w.to_f64();
    let linear = (sin_qpi * prod_f).abs() < 1e-10 * d0_1.min(d0_2);
    let acc = integrate_sommerfeld_gl16(&knots[..nk], q_f, inv_sqrt2z, |wu, th| {
        let th2 = th * th;
        let d1 = th2 * c0_1 + d0_1;
        let d2 = th2 * c0_2 + d0_2;
        let f = if linear {
            th * (1.0 - th2) * sin_qpi / (d1 * d2)
        } else {
            let num = th * (1.0 - th2) * sin_qpi * prod_f;
            let den = d1 * d2 + th2 * sin_2b_f * sin_2b_f;
            num.atan2(den)
        };
        wu * f
    });
    let factor = Wide::from_f64(2.0) / wide_pi();
    if linear {
        factor * prod_w * acc
    } else {
        factor * acc
    }
}

/// Carslaw–Sommerfeld reflection + integration-by-parts diffraction dual for the 2D planar wedge
/// (`z > 1.5` and `z * beta^2 > pi`), evaluated in 106-bit `Wide` with cancellation-free pairing.
#[allow(clippy::too_many_arguments)]
fn wedge_carslaw_sommerfeld_log_survival(
    mut h0_a: Wide,
    mut h1_a: Wide,
    mut h0_b: Wide,
    mut h1_b: Wide,
    mut r0_w: Wide,
    mut r1_w: Wide,
    z_w: Wide,
    beta_w: Wide,
    mut th0_w: Wide,
    mut phi0_w: Wide,
    mut th1_w: Wide,
    mut phi1_w: Wide,
) -> Wide {
    // Canonicalize by wall-swap and time-reversal symmetries so:
    //   0 < th0_w <= th1_w < beta_w, th0_w + th1_w <= beta_w,
    //   sin(th0) = h1_a / r0, sin(th1) = h1_b / r1, sin(phi1) = h0_b / r1.
    let min_th = if (th0_w - th1_w).hi <= 0.0 {
        th0_w
    } else {
        th1_w
    };
    let min_phi = if (phi0_w - phi1_w).hi <= 0.0 {
        phi0_w
    } else {
        phi1_w
    };
    if (min_phi - min_th).hi < 0.0 {
        std::mem::swap(&mut th0_w, &mut phi0_w);
        std::mem::swap(&mut th1_w, &mut phi1_w);
        std::mem::swap(&mut h0_a, &mut h1_a);
        std::mem::swap(&mut h0_b, &mut h1_b);
    }
    if (th1_w - th0_w).hi < 0.0 {
        std::mem::swap(&mut th0_w, &mut th1_w);
        std::mem::swap(&mut phi0_w, &mut phi1_w);
        std::mem::swap(&mut h0_a, &mut h0_b);
        std::mem::swap(&mut h1_a, &mut h1_b);
        std::mem::swap(&mut r0_w, &mut r1_w);
    }

    let pi_w = wide_pi();
    let one = Wide::from_f64(1.0);
    let dth_w = th1_w - th0_w;
    let sth_w = th1_w + th0_w;
    let q_w = pi_w / beta_w;
    let q_f = q_w.to_f64();
    let z_f = z_w.to_f64();
    let (_, cos_half_dth) = wide_sin_cos(dth_w * 0.5);
    let pos_e_shadow = z_w * cos_half_dth * cos_half_dth * 2.0;
    let has_diff = !(pos_e_shadow.hi > 0.0 && pos_e_shadow.exp2 > 13);
    let pref_shadow = wide_exp_neg(pos_e_shadow);

    // Use the very same image shift in the reflected ray and its
    // diffraction correction. Rounding the scaled angle first can flip
    // the half-weight of a ray on the shadow boundary.
    let shadow_shift = |psi: Wide, sign: f64| {
        let turns =
            ((-sign * std::f64::consts::PI - psi.to_f64()) / (2. * beta_w.to_f64())).round();
        beta_w * (2. * turns)
    };
    let diffraction = |psi: Wide, sign: f64| {
        let shift = shadow_shift(psi, sign);
        let delta = wide_wrap_pi(q_w * (pi_w + (shift + psi) * sign));
        let half = if delta.is_zero() {
            Wide::ZERO
        } else {
            Wide::from_f64(0.5 * delta.hi.signum())
        };
        half - wedge_ibp_j_wide(z_f, q_f, delta)
    };

    let gamma1 = h1_a * h1_b * 2.0;
    let gamma2 = h0_a * h0_b * 2.0;
    let cut = Wide::from_f64(1.5);
    if (gamma1 - cut).hi >= 0.0 && (gamma2 - cut).hi >= 0.0 {
        // Rare-hit interior sub-regime: P_hit <= exp(-gamma1) + exp(-gamma2) < 0.45.
        let min_gamma = if (gamma1 - gamma2).hi <= 0.0 {
            gamma1
        } else {
            gamma2
        };
        let min_gamma_f = min_gamma.to_f64();
        let g_minus_free_w = |psi_w: Wide, skip_m0: bool| -> Wide {
            // The first wall reflection is always inside the image fan.
            let mut acc = if skip_m0 {
                Wide::ZERO
            } else {
                wide_exp_neg(gamma1)
            };
            for step in [1_i32, -1_i32] {
                let mut m = step;
                while m.abs() <= 64 {
                    let aa = wide_abs(psi_w + beta_w * f64::from(2 * m));
                    let diff_pi = pi_w - aa;
                    if diff_pi.hi < 0.0 {
                        break;
                    }
                    if diff_pi.is_zero() {
                        acc = acc + pref_shadow * 0.5;
                    } else {
                        // At opposite corners the two angular arguments can
                        // coincide after rounding. Keep the wall distances and
                        // use β−Δθ = φ₁+θ₀ for the nearest rotation.
                        let pos_ex = if m == -1 && !skip_m0 {
                            gamma2
                        } else if m == -1 {
                            z_w * wide_sin_cos(beta_w).0 * wide_sin_cos(phi1_w + th0_w).0 * 2.
                        } else {
                            let (s_add, _) = wide_sin_cos((aa + dth_w) * 0.5);
                            let (s_sub, _) = wide_sin_cos((aa - dth_w) * 0.5);
                            z_w * s_add * s_sub * 2.0
                        };
                        if m.abs() >= 2
                            && (pos_ex.exp2 > 13 || pos_ex.to_f64() > min_gamma_f + 150.0)
                        {
                            break;
                        }
                        acc = acc + wide_exp_neg(pos_ex);
                    }
                    m += step;
                }
            }
            if has_diff {
                for sign in [1., -1.] {
                    acc = acc - pref_shadow * diffraction(psi_w, sign);
                }
            }
            acc
        };

        let p_hit = g_minus_free_w(sth_w, false) - g_minus_free_w(dth_w, true);
        if p_hit.hi <= 0.0 {
            return Wide::ZERO;
        }
        if (p_hit - one).hi >= 0.0 {
            return Wide::from_f64(-1.0e100);
        }
        return scaled_ln_1p(-p_hit);
    }

    // Near-barrier / moderate-survival sub-regime: evaluate P_surv directly in 106-bit Wide.
    let same_side = (th1_w - phi1_w).hi <= 0.0;
    let tiny_th0 = (q_w * th0_w).to_f64() < 1e-4;
    let sin_th0 = h1_a / r0_w;
    let (_, cos_th0) = wide_sin_cos(th0_w);
    let mut p_surv = Wide::ZERO;
    let mut straddle_half_steps: i32 = 0;

    let handle_single_m = |m: i32, p_surv: &mut Wide, straddle_half_steps: &mut i32| -> f64 {
        let two_m_beta = beta_w * f64::from(2 * m);
        let am = two_m_beta + dth_w;
        let ap = two_m_beta + sth_w;
        let dm_pi = pi_w - wide_abs(am);
        let dp_pi = pi_w - wide_abs(ap);
        let in_m = dm_pi.hi > 0.0;
        let eq_m = dm_pi.is_zero();
        let in_p = dp_pi.hi > 0.0;
        let eq_p = dp_pi.is_zero();
        if !in_m && !eq_m && !in_p && !eq_p {
            return f64::INFINITY;
        }

        if in_m && in_p {
            let (s_mb, _) = wide_sin_cos(beta_w * f64::from(m));
            let (s_mb_dth, _) = wide_sin_cos(beta_w * f64::from(m) + dth_w);
            let pos_em = z_w * s_mb * s_mb_dth * 2.0;
            let (s_2mb_th1, _) = wide_sin_cos(two_m_beta + th1_w);
            let dem = -(z_w * s_2mb_th1 * sin_th0 * 2.0);
            *p_surv = *p_surv + wide_exp_neg(pos_em) * wide_neg_expm1(dem);
            if pos_em.exp2 > 13 {
                f64::INFINITY
            } else {
                pos_em.to_f64()
            }
        } else if tiny_th0 {
            if in_m {
                let (_, c) = wide_sin_cos(am * 0.5);
                let ex_excess = z_w * c * c * 2.0;
                if has_diff {
                    *p_surv = *p_surv + pref_shadow * scaled_exp_m1(ex_excess);
                }
                *straddle_half_steps += 2;
            } else if eq_m {
                *straddle_half_steps += 1;
            }
            if in_p {
                let (_, c) = wide_sin_cos(ap * 0.5);
                let ex_excess = z_w * c * c * 2.0;
                if has_diff {
                    *p_surv = *p_surv - pref_shadow * scaled_exp_m1(ex_excess);
                }
                *straddle_half_steps -= 2;
            } else if eq_p {
                *straddle_half_steps -= 1;
            }
            if has_diff {
                pos_e_shadow.to_f64()
            } else {
                f64::INFINITY
            }
        } else {
            let mut best = f64::INFINITY;
            if in_m {
                let (s_mb, _) = wide_sin_cos(beta_w * f64::from(m));
                let (s_mb_dth, _) = wide_sin_cos(beta_w * f64::from(m) + dth_w);
                let pos_em = z_w * s_mb * s_mb_dth * 2.0;
                *p_surv = *p_surv + wide_exp_neg(pos_em);
                best = best.min(if pos_em.exp2 > 13 {
                    f64::INFINITY
                } else {
                    pos_em.to_f64()
                });
            } else if eq_m {
                *p_surv = *p_surv + pref_shadow * 0.5;
            }
            if in_p {
                let aa = wide_abs(ap);
                let (s_add, _) = wide_sin_cos((aa + dth_w) * 0.5);
                let (s_sub, _) = wide_sin_cos((aa - dth_w) * 0.5);
                let pos_ep = z_w * s_add * s_sub * 2.0;
                *p_surv = *p_surv - wide_exp_neg(pos_ep);
                best = best.min(if pos_ep.exp2 > 13 {
                    f64::INFINITY
                } else {
                    pos_ep.to_f64()
                });
            } else if eq_p {
                *p_surv = *p_surv - pref_shadow * 0.5;
            }
            best
        }
    };

    if same_side {
        // m = 0 exact survival term: -expm1(-2 * h1_a * h1_b).
        p_surv = p_surv + wide_neg_expm1_neg(gamma1);
        let sin_th1 = h1_b / r1_w;
        let (_, cos_th1) = wide_sin_cos(th1_w);
        for k in 1_i32..=32 {
            let a_w = beta_w * f64::from(2 * k);
            let a_pm = a_w + dth_w;
            let a_pp = a_w + sth_w;
            let a_mm = -a_w + dth_w;
            let a_mp = -a_w + sth_w;
            let all_out = (wide_abs(a_pm) - pi_w).hi > 0.0
                && (wide_abs(a_pp) - pi_w).hi > 0.0
                && (wide_abs(a_mm) - pi_w).hi > 0.0
                && (wide_abs(a_mp) - pi_w).hi > 0.0;
            if all_out {
                break;
            }
            let all_in = (pi_w - wide_abs(a_pm)).hi > 0.0
                && (pi_w - wide_abs(a_pp)).hi > 0.0
                && (pi_w - wide_abs(a_mm)).hi > 0.0
                && (pi_w - wide_abs(a_mp)).hi > 0.0;
            let min_pos_e = if all_in {
                let (s_a, c_a) = wide_sin_cos(a_w);
                let p_w = z_w * c_a * sin_th1 * sin_th0;
                let u_w = z_w * s_a * sin_th1 * cos_th0;
                let v_w = z_w * s_a * cos_th1 * sin_th0;
                let (s_half_a, _) = wide_sin_cos(a_w * 0.5);
                let pos_b =
                    z_w * (s_half_a * s_half_a * cos_th1 * cos_th0 * 2.0 + sin_th1 * sin_th0);
                if u_w.exp2 <= 1 && v_w.exp2 <= 1 && p_w.exp2 <= 1 {
                    let sh = |x: Wide| (scaled_exp_m1(x) - scaled_exp_m1(-x)) * 0.5;
                    let ch = |x: Wide| one + (scaled_exp_m1(x) + scaled_exp_m1(-x)) * 0.5;
                    let q_k = wide_exp_neg(pos_b)
                        * (sh(p_w) * ch(u_w) * ch(v_w) - ch(p_w) * sh(u_w) * sh(v_w))
                        * 4.0;
                    p_surv = p_surv + q_k;
                    if pos_b.exp2 > 13 {
                        f64::INFINITY
                    } else {
                        pos_b.to_f64()
                    }
                } else {
                    let e1 = handle_single_m(k, &mut p_surv, &mut straddle_half_steps);
                    let e2 = handle_single_m(-k, &mut p_surv, &mut straddle_half_steps);
                    e1.min(e2)
                }
            } else {
                let e1 = handle_single_m(k, &mut p_surv, &mut straddle_half_steps);
                let e2 = handle_single_m(-k, &mut p_surv, &mut straddle_half_steps);
                e1.min(e2)
            };
            if k >= 2 && min_pos_e > 150.0 {
                break;
            }
        }
    } else {
        // Opposite-side pairing: (m = k - 1, m = -k) for k >= 1.
        let sin_phi1 = h0_b / r1_w;
        let (_, cos_phi1) = wide_sin_cos(phi1_w);
        for k in 1_i32..=32 {
            let m1 = k - 1;
            let m2 = -k;
            let a1_m = beta_w * f64::from(2 * m1) + dth_w;
            let a1_p = beta_w * f64::from(2 * m1) + sth_w;
            let a2_m = beta_w * f64::from(2 * m2) + dth_w;
            let a2_p = beta_w * f64::from(2 * m2) + sth_w;
            let all_out = (wide_abs(a1_m) - pi_w).hi > 0.0
                && (wide_abs(a1_p) - pi_w).hi > 0.0
                && (wide_abs(a2_m) - pi_w).hi > 0.0
                && (wide_abs(a2_p) - pi_w).hi > 0.0;
            if all_out {
                break;
            }
            let all_in = (pi_w - wide_abs(a1_m)).hi > 0.0
                && (pi_w - wide_abs(a1_p)).hi > 0.0
                && (pi_w - wide_abs(a2_m)).hi > 0.0
                && (pi_w - wide_abs(a2_p)).hi > 0.0;
            let min_pos_e = if all_in {
                let c_w = beta_w * f64::from(2 * k - 1);
                let (s_c, c_c) = wide_sin_cos(c_w);
                let two_p = z_w * c_c * sin_phi1 * sin_th0 * 2.0;
                let two_u = z_w * s_c * sin_phi1 * cos_th0 * 2.0;
                let two_v = z_w * s_c * cos_phi1 * sin_th0 * 2.0;
                let (s_m1b, _) = wide_sin_cos(beta_w * f64::from(m1));
                let (s_m1b_dth, _) = wide_sin_cos(beta_w * f64::from(m1) + dth_w);
                let pos_em = z_w * s_m1b * s_m1b_dth * 2.0;
                if two_p.exp2 <= 1 && two_u.hi >= 0.0 && two_v.hi >= 0.0 {
                    let q_k = wide_exp_neg(pos_em)
                        * (wide_neg_expm1_neg(two_u) * wide_neg_expm1_neg(two_v)
                            - scaled_exp_m1(two_p) * (wide_exp_neg(two_u) + wide_exp_neg(two_v)));
                    p_surv = p_surv + q_k;
                    if pos_em.exp2 > 13 {
                        f64::INFINITY
                    } else {
                        pos_em.to_f64()
                    }
                } else {
                    let e1 = handle_single_m(m1, &mut p_surv, &mut straddle_half_steps);
                    let e2 = handle_single_m(m2, &mut p_surv, &mut straddle_half_steps);
                    e1.min(e2)
                }
            } else {
                let e1 = handle_single_m(m1, &mut p_surv, &mut straddle_half_steps);
                let e2 = handle_single_m(m2, &mut p_surv, &mut straddle_half_steps);
                e1.min(e2)
            };
            if k >= 2 && min_pos_e > 150.0 {
                break;
            }
        }
    }

    if has_diff {
        if !tiny_th0 {
            let mut diff_val = Wide::ZERO;
            for sign_s in [1.0_f64, -1.0_f64] {
                diff_val = diff_val + (diffraction(sth_w, sign_s) - diffraction(dth_w, sign_s));
            }
            p_surv = p_surv + pref_shadow * diff_val;
        } else {
            let a_pi = q_w * pi_w * 0.5;
            let c_half = q_w * th1_w * 0.5;
            let b_half = q_w * th0_w * 0.5;
            let (s1p, c1p) = wide_sin_cos(a_pi + c_half + b_half);
            let (s1m, c1m) = wide_sin_cos(a_pi + c_half - b_half);
            let (s2p, c2p) = wide_sin_cos(a_pi - c_half + b_half);
            let (s2m, c2m) = wide_sin_cos(a_pi - c_half - b_half);
            let d0_1 = (s1p * s1m).to_f64();
            let d0_2 = (s2p * s2m).to_f64();

            if d0_1 > 0.0 && d0_2 > 0.0 && straddle_half_steps == 0 {
                let (sin_qpi_w, _) = wide_sin_cos(q_w * pi_w);
                let (sin_qth0_w, _) = wide_sin_cos(q_w * th0_w);
                let sin_qth1_w = if same_side {
                    wide_sin_cos(q_w * th1_w).0
                } else {
                    wide_sin_cos(q_w * phi1_w).0
                };
                let prod_w = sin_qth0_w * sin_qth1_w;
                let comb = wedge_ibp_combined_4term(
                    z_f,
                    q_f,
                    sin_qpi_w.to_f64(),
                    sin_qth0_w,
                    prod_w,
                    d0_1,
                    (c1p * c1m).to_f64(),
                    d0_2,
                    (c2p * c2m).to_f64(),
                );
                p_surv = p_surv + pref_shadow * comb;
            } else {
                // Use the exact same `2*m*beta` integer shift as `handle_single_m` so signs match bit-for-bit.
                for sign_s in [1.0_f64, -1.0_f64] {
                    // Shadow boundary occurs where `2*m*beta + psi == -sign_s * pi`.
                    let two_m_beta = shadow_shift(dth_w, sign_s);
                    let dp_raw = q_w * (pi_w + (two_m_beta + sth_w) * sign_s);
                    let dm_raw = q_w * (pi_w + (two_m_beta + dth_w) * sign_s);
                    let crossed_zero = (dp_raw.hi * dm_raw.hi <= 0.0)
                        && (wide_abs(dp_raw).to_f64() + wide_abs(dm_raw).to_f64() < 0.1);
                    if crossed_zero {
                        let sp = if dp_raw.is_zero() {
                            0
                        } else if dp_raw.hi > 0.0 {
                            1
                        } else {
                            -1
                        };
                        let sm = if dm_raw.is_zero() {
                            0
                        } else if dm_raw.hi > 0.0 {
                            1
                        } else {
                            -1
                        };
                        straddle_half_steps += sp - sm;
                        p_surv = p_surv
                            - pref_shadow
                                * (wedge_ibp_j_wide(z_f, q_f, dp_raw)
                                    - wedge_ibp_j_wide(z_f, q_f, dm_raw));
                    } else {
                        let a_c = a_pi + c_half * sign_s;
                        let b_c = b_half * sign_s;
                        let (sin_2bc, _) = wide_sin_cos(q_w * th0_w * sign_s);
                        let ch_diff = wedge_ibp_single_channel_diff(z_f, q_f, a_c, b_c, sin_2bc);
                        p_surv = p_surv + pref_shadow * ch_diff;
                    }
                }
                if straddle_half_steps != 0 {
                    p_surv = p_surv + pref_shadow * (0.5 * f64::from(straddle_half_steps));
                }
            }
        }
    }

    if p_surv.is_zero() || p_surv.hi <= 0.0 {
        Wide::from_f64(-1.0e100)
    } else if (p_surv - one).hi >= 0.0 {
        Wide::ZERO
    } else {
        scaled_ln(p_surv)
    }
}

/// Joint log survival of two correlated bridges above zero.
/// Each pair of positive distances is measured into the survival region.
/// Pass the correlation of the signed distances, negating the asset
/// correlation for opposite-facing barriers. Values within 1e-12 of
/// either endpoint use the corresponding collinear limit.
pub fn wedge_2d_cell_log_survival(
    d0_prev: Wide,
    d0_next: Wide,
    dv0: Wide,
    d1_prev: Wide,
    d1_next: Wide,
    dv1: Wide,
    rho_eff: f64,
) -> Wide {
    let one = Wide::from_f64(1.0);
    let sd0 = scaled_sqrt(dv0);
    let sd1 = scaled_sqrt(dv1);
    let h0_a = d0_prev / sd0;
    let h0_b = d0_next / sd0;
    let h1_a = d1_prev / sd1;
    let h1_b = d1_next / sd1;

    if rho_eff == 0.0 {
        return single_cell_log_survival(d0_prev, d0_next, dv0)
            + single_cell_log_survival(d1_prev, d1_next, dv1);
    }
    if rho_eff >= 1.0 - 1e-12 {
        let da = h0_a - h1_a;
        let db = h0_b - h1_b;
        if (da.hi < 0.0 && db.hi > 0.0) || (da.hi > 0.0 && db.hi < 0.0) {
            return crossing_collinear_log_survival(h0_a, h1_a, h0_b, h1_b);
        }
        let (min_a, min_b) = if da.hi < 0.0 || (da.is_zero() && db.hi <= 0.0) {
            (h0_a, h0_b)
        } else {
            (h1_a, h1_b)
        };
        return single_cell_log_survival(min_a, min_b, one);
    }
    if rho_eff <= -1.0 + 1e-12 {
        // Doob / Anderson (1960) projective time change u(t) = t*H_b / ((1-t)*H_a + t*H_b)
        // maps the linear trapezoid -(1-t)*h0_a - t*h0_b < B(t) < (1-t)*h1_a + t*h1_b
        // onto a unit-width corridor with variance dv = 1 / (H_a * H_b).
        let h_a = h0_a + h1_a;
        let h_b = h0_b + h1_b;
        let d0 = h0_a / h_a;
        let u0 = h1_a / h_a;
        let d1 = h0_b / h_b;
        let u1 = h1_b / h_b;
        return corridor_cell_log_survival(d0, u0, d1, u1, one, d1 - d0, one / (h_a * h_b));
    }

    let rho_w = Wide::from_f64(rho_eff);
    let one_m_rho = one - rho_w;
    let one_p_rho = one + rho_w;
    let sin_beta_w = scaled_sqrt(one_m_rho * one_p_rho);
    let beta_w = wide_atan_pos(scaled_sqrt(one_p_rho / one_m_rho)) * 2.0;

    let ux_from_h = |h0: Wide, h1: Wide| -> Wide {
        if rho_eff > 0.0 {
            ((h0 - h1) + one_m_rho * h1) / sin_beta_w
        } else {
            (h0 + h1 * (-rho_eff)) / sin_beta_w
        }
    };
    let ux0_w = ux_from_h(h0_a, h1_a);
    let ux1_w = ux_from_h(h0_b, h1_b);
    let r0_w = scaled_sqrt(ux0_w * ux0_w + h1_a * h1_a);
    let r1_w = scaled_sqrt(ux1_w * ux1_w + h1_b * h1_b);
    let z_w = r0_w * r1_w;

    // Exact 106-bit (theta, beta - theta) pair anchored at the nearer wall (`min(th, beta - th) <= beta/2 < pi/2`).
    let angle_pair = |h0: Wide, h1: Wide| -> (Wide, Wide) {
        if (h1 - h0).hi <= 0.0 {
            let x_adj = ((h0 - h1) + one_m_rho * h1) / sin_beta_w;
            let th = wide_atan_pos(h1 / x_adj);
            (th, beta_w - th)
        } else {
            let x_adj = ((h1 - h0) + one_m_rho * h0) / sin_beta_w;
            let phi = wide_atan_pos(h0 / x_adj);
            (beta_w - phi, phi)
        }
    };
    let (th0_w, phi0_w) = angle_pair(h0_a, h1_a);
    let (th1_w, phi1_w) = angle_pair(h0_b, h1_b);

    let z_beta2 = z_w * beta_w * beta_w;
    if (z_w - Wide::from_f64(1.5)).hi <= 0.0 || (z_beta2 - wide_pi()).hi <= 0.0 {
        wedge_bessel_log_survival(z_w, beta_w, th0_w, phi0_w, th1_w, phi1_w)
    } else {
        wedge_carslaw_sommerfeld_log_survival(
            h0_a, h1_a, h0_b, h1_b, r0_w, r1_w, z_w, beta_w, th0_w, phi0_w, th1_w, phi1_w,
        )
    }
}
