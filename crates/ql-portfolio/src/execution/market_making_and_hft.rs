//! Inventory market making, high-frequency trading competition, latency arbitrage, and liquidity supply models.

use ql_ad::Real;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AvellanedaStoikovMmSpec<T: Real = f64> {
    pub mid_price: T,
    pub initial_inventory: T,
    pub horizon: T,
    pub num_steps: usize,
    pub volatility: T,
    pub risk_aversion: T,
    pub order_book_kappa: T,
    pub base_arrival_intensity: T,
    pub alpha_drift: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AvellanedaStoikovMmReport<T: Real> {
    pub reservation_price: T,
    pub optimal_bid_quote: T,
    pub optimal_ask_quote: T,
    pub optimal_bid_ask_spread: T,
    pub bid_fill_intensity: T,
    pub ask_fill_intensity: T,
    pub expected_inventory_trajectory: Vec<T>,
    pub expected_spread_capture_pnl: T,
}

pub fn solve_avellaneda_stoikov_market_making<T: Real>(
    spec: &AvellanedaStoikovMmSpec<T>,
) -> AvellanedaStoikovMmReport<T> {
    let n = spec.num_steps.max(1);
    let tau = spec.horizon.max_val(T::from_f64(1e-6));
    let dt = tau / n as f64;
    let gamma = spec.risk_aversion.max_val(T::from_f64(1e-8));
    let kappa = spec.order_book_kappa.max_val(T::from_f64(1e-8));
    let sig2 = spec.volatility * spec.volatility;

    // Reservation (indifference) price at t = 0: r(s, q, T) = s + alpha * T - q * gamma * sigma^2 * T
    let res_price =
        spec.mid_price + spec.alpha_drift * tau - spec.initial_inventory * gamma * sig2 * tau;
    let base_half_spread = (T::one() + gamma / kappa).ln() / kappa;
    let half_spread = base_half_spread + gamma * sig2 * tau * 0.5;
    let opt_bid = res_price - half_spread;
    let opt_ask = res_price + half_spread;
    let opt_spread = opt_ask - opt_bid;

    let delta_bid0 = spec.mid_price - opt_bid;
    let delta_ask0 = opt_ask - spec.mid_price;
    let lam_bid0 = spec.base_arrival_intensity * (-kappa * delta_bid0).exp();
    let lam_ask0 = spec.base_arrival_intensity * (-kappa * delta_ask0).exp();

    let mut q = spec.initial_inventory;
    let mut traj = Vec::with_capacity(n + 1);
    traj.push(q);
    let mut pnl = T::zero();

    for step in 0..n {
        let rem = tau * ((n - step) as f64 / n as f64);
        let r_t = spec.mid_price + spec.alpha_drift * rem - q * gamma * sig2 * rem;
        let hs_t = base_half_spread + gamma * sig2 * rem * 0.5;
        let db = (spec.mid_price - (r_t - hs_t))
            .max_val(T::from_f64(-20.0))
            .min_val(T::from_f64(20.0));
        let da = ((r_t + hs_t) - spec.mid_price)
            .max_val(T::from_f64(-20.0))
            .min_val(T::from_f64(20.0));
        let lb = spec.base_arrival_intensity * (-kappa * db).exp();
        let la = spec.base_arrival_intensity * (-kappa * da).exp();
        pnl += (lb * db + la * da + q * spec.alpha_drift - q * q * gamma * sig2 * 0.5) * dt;
        q += (lb - la) * dt;
        traj.push(q);
    }

    AvellanedaStoikovMmReport {
        reservation_price: res_price,
        optimal_bid_quote: opt_bid,
        optimal_ask_quote: opt_ask,
        optimal_bid_ask_spread: opt_spread,
        bid_fill_intensity: lam_bid0,
        ask_fill_intensity: lam_ask0,
        expected_inventory_trajectory: traj,
        expected_spread_capture_pnl: pnl,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GueantLehalleMarketMakingSpec<T: Real = f64> {
    pub max_inventory_q: usize,
    pub current_inventory_q: isize,
    pub horizon: T,
    pub num_time_steps: usize,
    pub volatility: T,
    pub risk_aversion_gamma: T,
    pub intensity_decay_k: T,
    pub base_intensity_a: T,
    pub terminal_inventory_penalty: T,
    pub adverse_selection_zeta: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GueantLehalleMarketMakingReport<T: Real = f64> {
    pub value_function_theta_grid: Vec<T>,
    pub optimal_bid_half_spreads_by_q: Vec<T>,
    pub optimal_ask_half_spreads_by_q: Vec<T>,
    pub current_optimal_bid_offset: T,
    pub current_optimal_ask_offset: T,
    pub current_reservation_price_skew: T,
    pub asymptotic_stationary_spread: T,
    pub logistic_rfq_optimal_bid_markup: T,
    pub logistic_rfq_optimal_ask_markup: T,
}

pub fn solve_gueant_lehalle_bounded_market_making<T: Real>(
    s: &GueantLehalleMarketMakingSpec<T>,
) -> GueantLehalleMarketMakingReport<T> {
    let q = s.max_inventory_q.max(1);
    let m = 2 * q + 1;
    let q_sq: Vec<f64> = (0..m)
        .map(|i| {
            let qi = i as isize - q as isize;
            (qi * qi) as f64
        })
        .collect();
    let k_safe = s.intensity_decay_k.max_val(T::from_f64(1e-12));
    let gam_safe = s.risk_aversion_gamma.max_val(T::from_f64(1e-12));
    let mut v = vec![T::zero(); m];
    for (i, vi) in v.iter_mut().enumerate() {
        *vi = (-s.intensity_decay_k * s.terminal_inventory_penalty * q_sq[i]).exp();
    }
    let ratio = s.risk_aversion_gamma / k_safe;
    let eta =
        s.base_intensity_a * (T::one() + ratio).pow(-(T::one() + s.intensity_decay_k / gam_safe));
    let dt = s.horizon / T::from_f64(s.num_time_steps.max(1) as f64);
    let eta_dt = eta * dt;
    let diag_decay: Vec<T> = q_sq
        .iter()
        .map(|&q2| {
            T::one()
                + T::from_f64(0.5 * q2)
                    * s.intensity_decay_k
                    * s.risk_aversion_gamma
                    * s.volatility
                    * s.volatility
                    * dt
        })
        .collect();
    let mut old = vec![T::zero(); m];
    for _ in 0..s.num_time_steps.max(1) {
        old.copy_from_slice(&v);
        for i in 0..m {
            let mut num = old[i];
            if i > 0 {
                num += eta_dt * old[i - 1];
            }
            if i + 1 < m {
                num += eta_dt * old[i + 1];
            }
            v[i] = (num / diag_decay[i]).max_val(T::from_f64(1e-14));
        }
    }
    let theta = v.iter().map(|x| x.ln() / k_safe).collect::<Vec<_>>();
    let base = (T::one() + ratio).ln() / gam_safe;
    let mut bid = vec![T::zero(); m];
    let mut ask = vec![T::zero(); m];
    for i in 0..m {
        if i + 1 < m {
            bid[i] = base + theta[i] - theta[i + 1] + s.adverse_selection_zeta;
        }
        if i > 0 {
            ask[i] = base + theta[i] - theta[i - 1] + s.adverse_selection_zeta;
        }
    }
    let idx = (s.current_inventory_q.clamp(-(q as isize), q as isize) + q as isize) as usize;
    let bid_idx = bid[idx];
    let ask_idx = ask[idx];
    let pb = T::from_f64(0.5)
        * s.risk_aversion_gamma
        * s.volatility
        * s.volatility
        * s.horizon
        * T::from_f64((2 * s.current_inventory_q + 1) as f64);
    let pa = T::from_f64(0.5)
        * s.risk_aversion_gamma
        * s.volatility
        * s.volatility
        * s.horizon
        * T::from_f64((-2 * s.current_inventory_q + 1) as f64);
    let solve = |mut x: T, p: T| {
        for _ in 0..8 {
            let z = (T::one() - s.intensity_decay_k * x).exp();
            let f = s.intensity_decay_k * (x - p) - T::one() - z;
            let fp = s.intensity_decay_k * (T::one() + z);
            x -= f / fp;
        }
        x
    };
    let lb = solve(T::zero(), pb);
    let la = solve(T::zero(), pa);
    GueantLehalleMarketMakingReport {
        value_function_theta_grid: theta,
        optimal_bid_half_spreads_by_q: bid,
        optimal_ask_half_spreads_by_q: ask,
        current_optimal_bid_offset: bid_idx,
        current_optimal_ask_offset: ask_idx,
        current_reservation_price_skew: T::from_f64(0.5) * (ask_idx - bid_idx),
        asymptotic_stationary_spread: T::from_f64(2.0) * base
            + T::from_f64(2.0) * s.adverse_selection_zeta,
        logistic_rfq_optimal_bid_markup: lb,
        logistic_rfq_optimal_ask_markup: la,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CarteaJaimungalPenalvaLobFillHjbSpec<T: Real = f64> {
    pub initial_inventory: usize,
    pub horizon_seconds: T,
    pub base_arrival_rate_lambda: T,
    pub fill_decay_kappa: T,
    pub running_inventory_penalty_phi: T,
    pub terminal_liquidation_penalty_alpha: T,
    pub ofi_short_term_drift: T,
    pub adverse_selection_cost: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CarteaJaimungalPenalvaLobFillHjbReport<T: Real = f64> {
    pub hjb_value_functions_by_q: Vec<T>,
    pub optimal_limit_depths_by_q: Vec<T>,
    pub optimal_fill_intensities_by_q: Vec<T>,
    pub expected_terminal_inventory: T,
    pub limit_vs_market_order_pickup: T,
    pub ofi_alpha_reservation_shift: T,
}

pub fn solve_cartea_jaimungal_penalva_lob_fill_hjb<T: Real>(
    s: &CarteaJaimungalPenalvaLobFillHjbSpec<T>,
) -> CarteaJaimungalPenalvaLobFillHjbReport<T> {
    let n = s.initial_inventory + 1;
    let horizon = s.horizon_seconds.max_val(T::from_f64(1e-8));
    let dt = horizon / T::from_f64(32.0);
    let mut vals = (0..n)
        .map(|q| -s.terminal_liquidation_penalty_alpha * T::from_f64((q * q) as f64))
        .collect::<Vec<_>>();
    vals[0] = T::zero();
    let kappa = s.fill_decay_kappa.max_val(T::from_f64(1e-8));
    for _ in 0..32 {
        // The recurrence at q only consumes q-1 from the previous sweep.  A
        // reverse in-place update therefore preserves the old value at q-1
        // and avoids allocating a full Dual vector on every time step.
        for q in (1..n).rev() {
            let qi = T::from_f64(q as f64);
            let diff = vals[q - 1] - vals[q];
            let intensity = s.base_arrival_rate_lambda
                * (-T::one() - kappa * s.adverse_selection_cost + kappa * diff).exp();
            let dh = s.running_inventory_penalty_phi * qi * qi
                - s.ofi_short_term_drift * qi
                - intensity / kappa;
            vals[q] -= dt * dh;
        }
        vals[0] = T::zero();
    }
    let mut depths = Vec::with_capacity(n);
    let mut intens = Vec::with_capacity(n);
    let smooth_max =
        |a: T, b: T| (a + b + ((a - b) * (a - b) + T::from_f64(1e-8)).sqrt()) / T::from_f64(2.0);
    for q in 0..n {
        if q == 0 {
            depths.push(T::zero());
            intens.push(s.base_arrival_rate_lambda);
        } else {
            let raw_delta = T::one() / kappa + s.adverse_selection_cost + vals[q] - vals[q - 1];
            let delta = smooth_max(raw_delta, T::from_f64(1e-4));
            depths.push(delta);
            intens.push(s.base_arrival_rate_lambda * (-kappa * delta).exp());
        }
    }
    let expected = T::from_f64(s.initial_inventory as f64)
        * (-intens.last().copied().unwrap_or(T::zero()) * horizon).exp();
    CarteaJaimungalPenalvaLobFillHjbReport {
        hjb_value_functions_by_q: vals,
        optimal_limit_depths_by_q: depths,
        optimal_fill_intensities_by_q: intens,
        expected_terminal_inventory: expected,
        limit_vs_market_order_pickup: s.base_arrival_rate_lambda * horizon,
        ofi_alpha_reservation_shift: s.ofi_short_term_drift - s.adverse_selection_cost,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarteaJaimungalLobMarketMakingSpec<T: Real = f64> {
    pub mid_price: T,
    pub current_inventory_q: T,
    pub running_inventory_penalty_phi: T,
    pub terminal_inventory_penalty_alpha: T,
    pub risk_aversion_gamma: T,
    pub asset_volatility: T,
    pub order_arrival_baseline_a: T,
    pub lob_depth_decay_kappa: T,
    pub remaining_horizon_tau: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarteaJaimungalLobMarketMakingReport<T: Real = f64> {
    pub riccati_inventory_coeff_theta: T,
    pub optimal_bid_depth_delta_minus: T,
    pub optimal_ask_depth_delta_plus: T,
    pub optimal_bid_quote: T,
    pub optimal_ask_quote: T,
    pub reservation_mid_price: T,
    pub inventory_quote_skew: T,
    pub total_quoted_spread: T,
    pub expected_instantaneous_spread_capture: T,
}

#[inline]
pub fn evaluate_cartea_jaimungal_lob_market_making<T: Real>(
    spec: &CarteaJaimungalLobMarketMakingSpec<T>,
) -> CarteaJaimungalLobMarketMakingReport<T> {
    let kappa = spec.lob_depth_decay_kappa.max_val(T::from_f64(1e-6));
    let tau = spec.remaining_horizon_tau.max_val(T::from_f64(1e-6));
    let inv_e = (-T::one()).exp();
    let theta = T::from_f64(0.5)
        * (spec.running_inventory_penalty_phi
            + spec.risk_aversion_gamma * spec.asset_volatility * spec.asset_volatility)
        * tau
        + spec.terminal_inventory_penalty_alpha
            / (T::one()
                + kappa
                    * spec.terminal_inventory_penalty_alpha
                    * spec.order_arrival_baseline_a
                    * inv_e
                    * tau);
    let two = T::from_f64(2.0);
    let q = spec.current_inventory_q;
    let delta_plus = T::one() / kappa + (two * q - T::one()) * theta;
    let delta_minus = T::one() / kappa - (two * q + T::one()) * theta;
    let ask_quote = spec.mid_price + delta_plus;
    let bid_quote = spec.mid_price - delta_minus;
    let res_mid = T::from_f64(0.5) * (ask_quote + bid_quote);
    let skew = -two * q * theta;
    let spread = ask_quote - bid_quote;
    let lam_plus = spec.order_arrival_baseline_a * (-kappa * delta_plus).exp();
    let lam_minus = spec.order_arrival_baseline_a * (-kappa * delta_minus).exp();
    let edge = lam_plus * delta_plus + lam_minus * delta_minus;

    CarteaJaimungalLobMarketMakingReport {
        riccati_inventory_coeff_theta: theta,
        optimal_bid_depth_delta_minus: delta_minus,
        optimal_ask_depth_delta_plus: delta_plus,
        optimal_bid_quote: bid_quote,
        optimal_ask_quote: ask_quote,
        reservation_mid_price: res_mid,
        inventory_quote_skew: skew,
        total_quoted_spread: spread,
        expected_instantaneous_spread_capture: edge,
    }
}

/// Input specification for the Guéant, Lehalle & Fernandez-Tapia (2012, *Mathematics and
/// Financial Economics* 6(4); 2013, *Risk*) & Avellaneda & Stoikov (2008, *QF* 8(3))
/// inventory-constrained optimal market-making bid/ask quote engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GueantLehalleTapiaMarketMakingSpec<T: Real> {
    /// Current market-maker inventory $q \in (-Q_{\max}, Q_{\max})$ (e.g., $3.0$ lots).
    pub current_inventory_q: T,
    /// Fundamental mid-price volatility $\sigma$ ($/sqrt(time), e.g., $0.45$).
    pub mid_price_volatility_sigma: T,
    /// CARA absolute risk-aversion parameter $\gamma > 0$ (e.g., $0.12$).
    pub risk_aversion_gamma: T,
    /// Exponential order-book liquidity intensity decay $\kappa > 0$ in $\Lambda(\delta) = A e^{-\kappa \delta}$ (e.g., $1.60$).
    pub order_intensity_decay_kappa: T,
    /// Baseline order arrival intensity $A > 0$ at zero spread (e.g., $18.0$).
    pub baseline_arrival_intensity_a: T,
    /// Remaining quoting horizon $T - t > 0$ (e.g., $0.50$).
    pub remaining_horizon_tau: T,
}

/// Analytics returned by [`evaluate_gueant_lehalle_tapia_inventory_market_making_quotes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GueantLehalleTapiaMarketMakingAnalytics<T: Real> {
    /// Optimal half-bid spread $\delta^b(q, \tau) = s - p^b$.
    pub optimal_bid_half_spread: T,
    /// Optimal half-ask spread $\delta^a(q, \tau) = p^a - s$.
    pub optimal_ask_half_spread: T,
    /// Inventory reservation-price skew $\delta^b(q) - \delta^a(q) > 0$ when $q > 0$.
    pub inventory_quote_skew: T,
    /// Expected instantaneous spread capture rate $\Lambda(\delta^b)\delta^b + \Lambda(\delta^a)\delta^a$.
    pub expected_instantaneous_spread_capture: T,
}

/// Evaluates the Guéant, Lehalle & Fernandez-Tapia (2012, Proposition 1–2) &
/// Avellaneda & Stoikov (2008) optimal bid and ask half-spreads:
/// $$\delta^b(q) = \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right) + \frac{2q + 1}{2}\gamma\sigma^2\tau_{\text{eff}}, \qquad \delta^a(q) = \frac{1}{\gamma}\ln\!\left(1 + \frac{\gamma}{\kappa}\right) - \frac{2q - 1}{2}\gamma\sigma^2\tau_{\text{eff}},$$
/// where $\tau_{\text{eff}} = \frac{\tau}{1 + \eta_{\text{GLFT}}\tau}$ with $\eta_{\text{GLFT}} = \sqrt{A\gamma\sigma^2 / \kappa}$ incorporates the GLFT asymptotic horizon saturation scale.
#[inline]
pub fn evaluate_gueant_lehalle_tapia_inventory_market_making_quotes<T: Real>(
    spec: &GueantLehalleTapiaMarketMakingSpec<T>,
) -> GueantLehalleTapiaMarketMakingAnalytics<T> {
    let q = spec.current_inventory_q;
    let sig = spec.mid_price_volatility_sigma;
    let gamma = spec.risk_aversion_gamma;
    let kappa = spec.order_intensity_decay_kappa;
    let a_int = spec.baseline_arrival_intensity_a;
    let tau = spec.remaining_horizon_tau;
    let half = T::from_f64(0.5);

    let base_markup = (T::one() + gamma / kappa).ln() / gamma;

    // GLFT asymptotic characteristic relaxation rate c_glft = sqrt(0.5 * gamma * sigma^2 * A * kappa * (1 + gamma/kappa)^{-(1 + kappa/gamma)})
    let eta_glft = (a_int * gamma * sig * sig / kappa).sqrt();
    let tau_eff = tau / (T::one() + eta_glft * tau);
    let inv_step = gamma * sig * sig * tau_eff;

    let delta_b = base_markup + (q + half) * inv_step;
    let delta_a = base_markup - (q - half) * inv_step;
    let skew = delta_b - delta_a;

    let lam_b = a_int * (-kappa * delta_b).exp();
    let lam_a = a_int * (-kappa * delta_a).exp();
    let capture = lam_b * delta_b + lam_a * delta_a;

    GueantLehalleTapiaMarketMakingAnalytics {
        optimal_bid_half_spread: delta_b,
        optimal_ask_half_spread: delta_a,
        inventory_quote_skew: skew,
        expected_instantaneous_spread_capture: capture,
    }
}

/// Input specification for the Budish, Cramton & Shim (2015, *Quarterly Journal
/// of Economics* 130(4), "The High-Frequency Trading Arms Race: Frequent Batch
/// Auctions as a Market Design Response") Continuous Limit-Order-Book Sniping
/// Latency Tax vs. Frequent Batch Auction Equilibrium Spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudishCramtonShimFrequentBatchAuctionSpec<T: Real> {
    /// Poisson arrival rate of public value jumps $\lambda_{\text{jump}} > 0$.
    pub fundamental_jump_intensity_lambda_j: T,
    /// Poisson arrival rate of liquidity-motivated investor trades $\lambda_{\text{invest}} > 0$.
    pub investor_arrival_intensity_lambda_i: T,
    /// Mean absolute size of fundamental value jumps $\sigma_{\text{jump}} > 0$.
    pub mean_jump_size_sigma_j: T,
    /// Number of competing high-frequency traders $N_{\text{HFT}} \ge 2$.
    pub competing_hft_count_n: T,
    /// Per-trader speed technology investment cost $c_{\text{speed}} > 0$.
    pub speed_technology_cost_c_speed: T,
    /// Communication/reaction latency window $\delta_{\text{lat}} > 0$.
    pub reaction_latency_delta: T,
    /// Frequent Batch Auction interval $\tau_{\text{batch}} > \delta_{\text{lat}}$.
    pub batch_auction_interval_tau: T,
}

/// Analytics returned by [`evaluate_budish_cramton_shim_frequent_batch_auction_sniping`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudishCramtonShimFrequentBatchAuctionAnalytics<T: Real> {
    /// Continuous limit-order-book equilibrium bid-ask spread $s_{\text{CLOB}}^*$.
    pub continuous_lob_equilibrium_spread: T,
    /// Probability that a jump event is resolved inside a batch auction rather than sniped $\pi_{\text{safe}}$.
    pub batch_auction_unsniped_fraction: T,
    /// Frequent Batch Auction equilibrium bid-ask spread $s_{\text{FBA}}^* < s_{\text{CLOB}}^*$.
    pub frequent_batch_auction_spread: T,
    /// Investor welfare / spread reduction gain $s_{\text{CLOB}}^* - s_{\text{FBA}}^*$.
    pub sniping_latency_tax_elimination_gain: T,
}

/// Evaluates the Budish, Cramton & Shim (2015, *QJE* 130(4)) continuous limit
/// order book (CLOB) vs. Frequent Batch Auction (FBA) equilibrium:
/// $$\lambda_{\text{invest}} \frac{s_{\text{CLOB}}^*}{2}
///   = \lambda_{\text{jump}} \frac{N-1}{N}\left(\sigma_{\text{jump}} - \frac{s_{\text{CLOB}}^*}{2}\right) + c_{\text{speed}},$$
/// whereas batching over interval $\tau_{\text{batch}}$ reduces the sniping zone to $\delta_{\text{lat}} / \tau_{\text{batch}}$.
#[inline(always)]
pub fn evaluate_budish_cramton_shim_frequent_batch_auction_sniping<T: Real>(
    spec: &BudishCramtonShimFrequentBatchAuctionSpec<T>,
) -> BudishCramtonShimFrequentBatchAuctionAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let lam_j = spec
        .fundamental_jump_intensity_lambda_j
        .max_val(T::from_f64(1e-4));
    let lam_i = spec
        .investor_arrival_intensity_lambda_i
        .max_val(T::from_f64(1e-3));
    let sig_j = spec.mean_jump_size_sigma_j.max_val(T::from_f64(1e-4));
    let n_hft = spec.competing_hft_count_n.max_val(two);
    let c_spd = spec.speed_technology_cost_c_speed.max_val(T::zero());
    let delta_lat = spec.reaction_latency_delta.max_val(T::from_f64(1e-6));
    let tau_b = spec
        .batch_auction_interval_tau
        .max_val(delta_lat * T::from_f64(1.2));

    let snipe_share = (n_hft - one) / n_hft;
    // Zero-profit market-making condition in CLOB:
    // (lam_i + lam_j * (N-1)/N) * (s_CLOB / 2) = lam_j * (N-1)/N * sig_j + c_speed
    let s_clob = two * (lam_j * snipe_share * sig_j + c_spd) / (lam_i + lam_j * snipe_share);

    // In Frequent Batch Auctions, only jumps occurring in the final delta_lat / tau_b window are snipeable
    let snipe_prob_fba = delta_lat / tau_b;
    let p_safe = one - snipe_prob_fba;
    let eff_lam_j = lam_j * snipe_prob_fba;
    let s_fba = two * (eff_lam_j * snipe_share * sig_j + snipe_prob_fba * c_spd)
        / (lam_i + eff_lam_j * snipe_share);
    let welfare_gain = s_clob - s_fba;

    BudishCramtonShimFrequentBatchAuctionAnalytics {
        continuous_lob_equilibrium_spread: s_clob,
        batch_auction_unsniped_fraction: p_safe,
        frequent_batch_auction_spread: s_fba,
        sniping_latency_tax_elimination_gain: welfare_gain,
    }
}

/// Input specification for the Biais, Foucault & Moinas (2015, *Journal of
/// Financial Economics* 116(2), "Equilibrium Fast Trading") Fast-Trading Arms
/// Race, Adverse-Selection Externality & Pigouvian Microwave-Technology Tax
/// engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisFoucaultMoinasFastTradingSpec<T: Real> {
    /// Private valuation / hedging gains-from-trade surplus $G_{\text{trade}} > 0$ of speed-assisted search.
    pub fast_search_gains_from_trade_g: T,
    /// Adverse-selection rent $A_{\text{adv}} > 0$ extracted by fast traders from slow liquidity providers.
    pub adverse_selection_rent_a: T,
    /// Fixed technology subscription cost $C_{\text{fast}} > 0$ of low-latency microwave/co-location access.
    pub fast_trading_technology_cost_c: T,
    /// Cross-sectional heterogeneity dispersion $\sigma_{\text{type}} > 0$ of institutional trading needs.
    pub institutional_type_dispersion_sigma: T,
    /// Market illiquidity deadweight loss multiplier $\lambda_{\text{dw}} > 0$ per unit of adverse selection.
    pub illiquidity_deadweight_multiplier_lambda: T,
}

/// Analytics returned by [`evaluate_biais_foucault_moinas_equilibrium_fast_trading`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiaisFoucaultMoinasFastTradingAnalytics<T: Real> {
    /// Laissez-faire equilibrium fraction of fast institutions $\alpha_{\text{eq}} \in (0, 1)$.
    pub laissez_faire_fast_fraction_alpha_eq: T,
    /// Socially optimal planner fraction of fast institutions $\alpha_{\text{opt}} < \alpha_{\text{eq}}$.
    pub socially_optimal_fast_fraction_alpha_opt: T,
    /// Overinvestment wedge in fast-trading technology $\alpha_{\text{eq}} - \alpha_{\text{opt}} > 0$.
    pub fast_trading_overinvestment_wedge: T,
    /// Optimal Biais-Foucault-Moinas Pigouvian fast-trading tax $\tau_{\text{BFM}}^*$ restoring social optimality.
    pub pigouvian_fast_trading_tax: T,
}

/// Evaluates the Biais, Foucault & Moinas (2015, *JFE* 116(2), Propositions 2–4)
/// equilibrium vs. socially optimal investment in fast-trading technology:
/// because institutions internalize private adverse-selection rents $A_{\text{adv}}$
/// in addition to fundamental gains from trade $G_{\text{trade}}$, laissez-faire
/// equilibrium yields excessive investment ($\alpha_{\text{eq}} > \alpha_{\text{opt}}$),
/// which is corrected by a Pigouvian tax $\tau_{\text{BFM}}^* = A_{\text{adv}}(1 + \lambda_{\text{dw}}\alpha_{\text{opt}})$.
#[inline]
pub fn evaluate_biais_foucault_moinas_equilibrium_fast_trading<T: Real>(
    spec: &BiaisFoucaultMoinasFastTradingSpec<T>,
) -> BiaisFoucaultMoinasFastTradingAnalytics<T> {
    let one = T::one();
    let g_trade = spec
        .fast_search_gains_from_trade_g
        .max_val(T::from_f64(1e-3));
    let a_adv = spec.adverse_selection_rent_a.max_val(T::from_f64(1e-3));
    let c_fast = spec
        .fast_trading_technology_cost_c
        .max_val(T::from_f64(1e-3));
    let sig_type = spec
        .institutional_type_dispersion_sigma
        .max_val(T::from_f64(0.05));
    let lam_dw = spec
        .illiquidity_deadweight_multiplier_lambda
        .max_val(T::from_f64(0.05));

    // Private net benefit of becoming fast includes adverse selection rent a_adv
    let z_eq = (g_trade + a_adv - c_fast) / sig_type;
    let alpha_eq = one / (one + (-z_eq).exp());

    // Social planner internalizes that adverse-selection rent is a transfer + deadweight loss lam_dw * a_adv
    let z_opt = (g_trade - lam_dw * a_adv - c_fast) / sig_type;
    let alpha_opt = one / (one + (-z_opt).exp());

    let overinvest = alpha_eq - alpha_opt;
    let pigou_tax = a_adv * (one + lam_dw * (one + alpha_opt));

    BiaisFoucaultMoinasFastTradingAnalytics {
        laissez_faire_fast_fraction_alpha_eq: alpha_eq,
        socially_optimal_fast_fraction_alpha_opt: alpha_opt,
        fast_trading_overinvestment_wedge: overinvest,
        pigouvian_fast_trading_tax: pigou_tax,
    }
}

/// Input specification for the Menkveld (2013, *Journal of Financial Markets*
/// 16(4), 712–740, "High Frequency Trading and the New Market Makers")
/// Multi-Venue High-Frequency Market-Making Positioning vs. Inventory Decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenkveldMultiVenueHftMarketMakingSpec<T: Real> {
    /// Effective quoted half-spread in bps $s_{\text{half,bps}} > 0$.
    pub quoted_half_spread_bps: T,
    /// Daily passive market-making volume across incumbent and entrant venues $V_{\text{pass}} > 0$.
    pub passive_venue_volume_v: T,
    /// Adverse selection fraction of passive fills $\alpha_{\text{adv}} \in (0, 1)$.
    pub adverse_selection_fill_fraction_alpha: T,
    /// Entrant venue liquidity-provider maker rebate in bps $r_{\text{maker,bps}} > 0$.
    pub entrant_venue_maker_rebate_bps: T,
    /// RMS inventory position across venues $I_{\text{rms}} > 0$.
    pub rms_inventory_position_i: T,
    /// Intraday inventory mean-reversion speed $\kappa_{\text{inv}} > 0$.
    pub inventory_mean_reversion_speed_kappa: T,
    /// Intraday fundamental return volatility $\sigma_{\text{intra}} > 0$.
    pub intraday_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_menkveld_multi_venue_hft_market_making`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenkveldMultiVenueHftMarketMakingAnalytics<T: Real> {
    /// Net price-positioning spread revenue $\pi_{\text{pos}}$.
    pub price_positioning_spread_revenue: T,
    /// Multi-venue maker fee-rebate revenue $\pi_{\text{rebate}}$.
    pub multi_venue_rebate_revenue: T,
    /// Mean-reverting inventory-holding loss $\mathcal{L}_{\text{inv}} > 0$.
    pub inventory_holding_cost_loss: T,
    /// Net daily HFT market-making profit $\Pi_{\text{HFT}} = \pi_{\text{pos}} + \pi_{\text{rebate}} - \mathcal{L}_{\text{inv}}$.
    pub net_hft_market_making_profit: T,
}

/// Evaluates the Menkveld (2013, *JFM* 16(4)) decomposition of cross-venue HFT
/// market-maker net trading revenue into **passive price-positioning revenue**
/// $\pi_{\text{pos}}$, **entrant-venue maker rebates** $\pi_{\text{rebate}}$,
/// and **mean-reverting inventory-holding losses** $\mathcal{L}_{\text{inv}}$:
/// $$\pi_{\text{pos}} = 10^{-4} V_{\text{pass}}\,s_{\text{half,bps}}(1 - \alpha_{\text{adv}}), \qquad \pi_{\text{rebate}} = 10^{-4} V_{\text{pass}}\,r_{\text{maker,bps}},$$
/// $$\mathcal{L}_{\text{inv}} = \frac{\sigma_{\text{intra}}^2 I_{\text{rms}}^2}{2\kappa_{\text{inv}}}, \qquad \Pi_{\text{HFT}} = \pi_{\text{pos}} + \pi_{\text{rebate}} - \mathcal{L}_{\text{inv}}.$$
#[inline]
pub fn evaluate_menkveld_multi_venue_hft_market_making<T: Real>(
    spec: &MenkveldMultiVenueHftMarketMakingSpec<T>,
) -> MenkveldMultiVenueHftMarketMakingAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let bp_scale = T::from_f64(1e-4);

    let s_half = spec.quoted_half_spread_bps.max_val(T::from_f64(0.05));
    let vol_v = spec.passive_venue_volume_v.max_val(T::from_f64(1.0));
    let alpha = spec
        .adverse_selection_fill_fraction_alpha
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let reb = spec
        .entrant_venue_maker_rebate_bps
        .max_val(T::from_f64(0.0));
    let inv_i = spec.rms_inventory_position_i.max_val(T::from_f64(0.1));
    let kappa = spec
        .inventory_mean_reversion_speed_kappa
        .max_val(T::from_f64(0.05));
    let sigma = spec.intraday_volatility_sigma.max_val(T::from_f64(0.001));

    let pi_pos = bp_scale * vol_v * s_half * (one - alpha);
    let pi_reb = bp_scale * vol_v * reb;
    let loss_inv = (sigma * sigma * inv_i * inv_i) / (two * kappa);
    let net_pnl = pi_pos + pi_reb - loss_inv;

    MenkveldMultiVenueHftMarketMakingAnalytics {
        price_positioning_spread_revenue: pi_pos,
        multi_venue_rebate_revenue: pi_reb,
        inventory_holding_cost_loss: loss_inv,
        net_hft_market_making_profit: net_pnl,
    }
}

/// Configuration for Foucault, Hombert & Roşu (2016) fast news-trading and
/// long-horizon fundamental execution model.
///
/// Reference: Foucault, T., Hombert, J., & Roşu, I. (2016),
/// "News Trading and Speed", *Journal of Finance* 71(1), 335–382.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultHombertRosuNewsSpeedConfig<T: Real> {
    /// Public news innovation variance $\sigma_{\text{news}}^2$ observed one step early by fast traders.
    pub news_innovation_variance: T,
    /// Private long-run fundamental residual variance $\sigma_{\text{fund}}^2$.
    pub fundamental_residual_variance: T,
    /// Uninformed liquidity noise-trade variance $\sigma_u^2$.
    pub noise_trading_variance: T,
    /// Fundamental information decay / mean-reversion rate $\kappa_v$.
    pub fundamental_decay_rate: T,
    /// Speculator speed advantage parameter $\eta_{\text{speed}} \in (0, 1]$.
    pub latency_advantage_factor: T,
}

impl Default for FoucaultHombertRosuNewsSpeedConfig<f64> {
    fn default() -> Self {
        Self {
            news_innovation_variance: 0.016,
            fundamental_residual_variance: 0.028,
            noise_trading_variance: 0.045,
            fundamental_decay_rate: 0.30,
            latency_advantage_factor: 0.85,
        }
    }
}

/// Output report for [`evaluate_foucault_hombert_rosu_news_speed_execution`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoucaultHombertRosuNewsSpeedReport<T: Real> {
    /// Equilibrium Kyle price impact lambda $\lambda_{\text{fast}}$ when the speculator has speed advantage.
    pub fast_equilibrium_kyle_lambda: T,
    /// Benchmark Kyle price impact lambda $\lambda_{\text{slow}}$ without news speed advantage.
    pub slow_benchmark_kyle_lambda: T,
    /// Fast speculator's news-trading intensity $\gamma_{\text{news}}$.
    pub news_trading_intensity: T,
    /// Fast speculator's fundamental-forecasting intensity $\beta_{\text{fund}}$.
    pub fundamental_trading_intensity: T,
    /// Share of speculator expected profit derived from high-frequency news front-running.
    pub news_latency_profit_share: T,
    /// Short-lag order-flow autocorrelation induced by combined news and fundamental trading.
    pub order_flow_autocorrelation: T,
}

/// Evaluates the Foucault, Hombert & Roşu (2016) dynamic Kyle model comparing a
/// fast speculator who trades on advance public news announcements and private
/// fundamental forecasts against a slow speculator benchmark.
#[inline]
pub fn evaluate_foucault_hombert_rosu_news_speed_execution<T: Real>(
    cfg: &FoucaultHombertRosuNewsSpeedConfig<T>,
) -> FoucaultHombertRosuNewsSpeedReport<T> {
    let v_news = cfg.news_innovation_variance;
    let v_fund = cfg.fundamental_residual_variance;
    let v_u = cfg.noise_trading_variance;
    let kappa = cfg.fundamental_decay_rate;
    let speed = cfg.latency_advantage_factor;

    let eff_news_var = speed * v_news;
    let lam_slow = ((v_fund * kappa) / (T::from_f64(4.0) * v_u)).sqrt();
    let lam_fast = ((v_fund * kappa + eff_news_var) / (T::from_f64(4.0) * v_u)).sqrt();

    let gamma_news = speed * (v_u / (eff_news_var + v_fund * kappa)).sqrt();
    let beta_fund = (kappa * v_u / (v_fund + eff_news_var)).sqrt();

    let pi_news = T::from_f64(0.5) * eff_news_var / lam_fast;
    let pi_fund = T::from_f64(0.5) * v_fund * kappa / lam_fast;
    let news_share = pi_news / (pi_news + pi_fund);

    let autocorr = (T::one() - kappa) * (v_fund / (v_fund + eff_news_var + v_u))
        + T::from_f64(0.25) * speed * (v_news / (v_news + v_u));

    FoucaultHombertRosuNewsSpeedReport {
        fast_equilibrium_kyle_lambda: lam_fast,
        slow_benchmark_kyle_lambda: lam_slow,
        news_trading_intensity: gamma_news,
        fundamental_trading_intensity: beta_fund,
        news_latency_profit_share: news_share,
        order_flow_autocorrelation: autocorr,
    }
}

/// Configuration for the Hendershott, Jones & Menkveld (2011) algorithmic trading liquidity & spread decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottJonesMenkveldAlgoLiquidityConfig<T: Real> {
    /// Normalized electronic message traffic / algorithmic trading intensity $AT_i$ (messages per $100 volume).
    pub algorithmic_message_intensity: T,
    /// Baseline pre-autoquote effective half-spread $s_0$ (in bps).
    pub baseline_effective_spread_bps: T,
    /// Baseline adverse-selection price impact component $\pi_0$ (in bps).
    pub baseline_adverse_selection_bps: T,
    /// Algorithmic quote-sniping defense efficiency $\eta_{\text{algo}} > 0$.
    pub algo_quote_defense_efficiency: T,
    /// Order-processing / inventory holding cost $c_{\text{inv}}$ (in bps).
    pub inventory_holding_cost_bps: T,
}

/// Report for the Hendershott, Jones & Menkveld (2011) algorithmic trading liquidity & spread decomposition engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottJonesMenkveldAlgoLiquidityReport<T: Real> {
    /// Post-AT effective half-spread $ES_i$ (in bps).
    pub effective_half_spread_bps: T,
    /// 5-minute price-impact (adverse selection) component $\Delta P_{\text{adv}}$ (in bps).
    pub adverse_selection_price_impact_bps: T,
    /// Realized spread (liquidity-provider gross revenue $RS_i = ES_i - \Delta P_{\text{adv}}$, in bps).
    pub dealer_realized_spread_bps: T,
    /// Share of price discovery occurring through quotes rather than trades $\in (0, 1)$.
    pub quote_driven_discovery_share: T,
    /// Effective half-spread profile across AT intensity levels `[0.5, 1.0, 2.0, 4.0]` (in bps).
    pub at_intensity_effective_spreads_bps: [T; 4],
}

/// Evaluates the Hendershott, Jones & Menkveld (2011) algorithmic trading effective/realized spread and adverse selection model.
///
/// Reference: Hendershott, T., Jones, C. M. & Menkveld, A. J. (2011), *"Does Algorithmic Trading
/// Improve Liquidity?"*, *Journal of Finance* 66(1), 1–33.
#[inline]
pub fn evaluate_hendershott_jones_menkveld_algo_liquidity_spread<T: Real>(
    cfg: &HendershottJonesMenkveldAlgoLiquidityConfig<T>,
) -> HendershottJonesMenkveldAlgoLiquidityReport<T> {
    let at_int = cfg.algorithmic_message_intensity.max_val(T::from_f64(0.10));
    let s0 = cfg.baseline_effective_spread_bps.max_val(T::from_f64(2.0));
    let pi0 = cfg.baseline_adverse_selection_bps.max_val(T::from_f64(0.5));
    let eta = cfg.algo_quote_defense_efficiency.max_val(T::from_f64(0.05));
    let c_inv = cfg.inventory_holding_cost_bps.max_val(T::from_f64(0.2));

    let eval_at_intensity = |at_lvl: T| -> (T, T, T) {
        let adv_sel = pi0 / (T::one() + T::from_f64(0.55) * eta * at_lvl);
        let realized = c_inv * (T::one() + T::from_f64(0.22) * (at_lvl / (T::one() + at_lvl)))
            + T::from_f64(0.08) * s0 * (-T::from_f64(0.15) * at_lvl).exp();
        let eff_spread = adv_sel + realized;
        (eff_spread, adv_sel, realized)
    };

    let (effective_half_spread_bps, adverse_selection_price_impact_bps, dealer_realized_spread_bps) =
        eval_at_intensity(at_int);

    let quote_info = T::from_f64(0.45) + T::from_f64(0.50) * eta * at_int;
    let quote_driven_discovery_share =
        quote_info / (quote_info + T::from_f64(0.35) + T::from_f64(0.02) * pi0);

    let grid = [0.5, 1.0, 2.0, 4.0];
    let at_intensity_effective_spreads_bps = core::array::from_fn(|idx| {
        let a_val = grid[idx];
        let (es_a, _, _) = eval_at_intensity(T::from_f64(a_val));
        es_a
    });

    HendershottJonesMenkveldAlgoLiquidityReport {
        effective_half_spread_bps,
        adverse_selection_price_impact_bps,
        dealer_realized_spread_bps,
        quote_driven_discovery_share,
        at_intensity_effective_spreads_bps,
    }
}

/// Configuration for the Brogaard–Hendershott–Riordan (2014) state-space decomposition
/// of high-frequency trading aggressive/passive order flow and price discovery.
///
/// Reference: Brogaard, J., Hendershott, T. & Riordan, R. (2014), *"High-Frequency
/// Trading and Price Discovery"*, *Review of Financial Studies* 27(8), 2267–2306.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrogaardHendershottRiordanHftDiscoveryConfig<T> {
    /// Aggressive (liquidity-demanding) HFT net order imbalance $OFI^{\text{HFT+}}_t$.
    pub hft_aggressive_order_imbalance: T,
    /// Passive (liquidity-supplying) HFT limit order imbalance $OFI^{\text{HFT-}}_t$.
    pub hft_passive_limit_imbalance: T,
    /// Permanent efficient-price impact slope $\lambda_{\text{perm}}$ (bps per unit flow).
    pub permanent_information_beta_bps: T,
    /// Pre-existing non-HFT transitory pricing error $s_{t-1}$ (bps).
    pub transitory_pricing_error_bps: T,
    /// Adverse selection cost suffered on passive HFT limit orders (bps).
    pub adverse_selection_passive_cost_bps: T,
}

/// Output report for the Brogaard–Hendershott–Riordan (2014) HFT price discovery model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrogaardHendershottRiordanHftDiscoveryReport<T> {
    /// Permanent efficient-price innovation driven by HFT order flow (bps).
    pub permanent_efficient_price_innovation_bps: T,
    /// Reduction in transitory pricing noise induced by HFT trading (bps).
    pub transitory_noise_dampening_bps: T,
    /// Net HFT trading revenue across aggressive and passive strategies (bps).
    pub net_hft_trading_revenue_bps: T,
    /// HFT state-space permanent information share ratio $\in (0, 1)$.
    pub information_share_ratio: T,
}

/// Evaluates the Brogaard–Hendershott–Riordan (2014) HFT price discovery state-space model.
#[inline(always)]
pub fn evaluate_brogaard_hendershott_riordan_hft_price_discovery<T: Real>(
    cfg: &BrogaardHendershottRiordanHftDiscoveryConfig<T>,
) -> BrogaardHendershottRiordanHftDiscoveryReport<T> {
    let aggr = cfg.hft_aggressive_order_imbalance;
    let pass = cfg.hft_passive_limit_imbalance;
    let beta_perm = cfg.permanent_information_beta_bps.max_val(T::from_f64(0.2));
    let trans_err = cfg.transitory_pricing_error_bps;
    let adv_cost = cfg
        .adverse_selection_passive_cost_bps
        .max_val(T::from_f64(0.1));

    let permanent_efficient_price_innovation_bps =
        beta_perm * aggr + T::from_f64(0.35) * adv_cost * pass;
    let transitory_noise_dampening_bps =
        T::from_f64(0.62) * trans_err * aggr.abs() - T::from_f64(0.28) * pass * trans_err;
    let aggr_revenue = aggr * (beta_perm * T::from_f64(0.55) + T::from_f64(0.40) * trans_err);
    let pass_revenue = pass.abs() * (T::from_f64(1.35) * trans_err.abs() - adv_cost);
    let net_hft_trading_revenue_bps = aggr_revenue + pass_revenue;
    let perm_var = permanent_efficient_price_innovation_bps
        * permanent_efficient_price_innovation_bps
        + T::from_f64(1.5);
    let trans_var = trans_err * trans_err + adv_cost * adv_cost + T::from_f64(1.0);
    let information_share_ratio = perm_var / (perm_var + trans_var);

    BrogaardHendershottRiordanHftDiscoveryReport {
        permanent_efficient_price_innovation_bps,
        transitory_noise_dampening_bps,
        net_hft_trading_revenue_bps,
        information_share_ratio,
    }
}

// ---------------------------------------------------------------------------
// O'Hara (2015) — High-Frequency Market Microstructure & Phantom Liquidity Toxicity
// ---------------------------------------------------------------------------

/// Specification for the O'Hara (2015, *Journal of Financial Economics* 116(2),
/// 257–270) high-frequency market microstructure model of sub-millisecond
/// quote-to-trade ratios, phantom cancelation liquidity, and volume-clock toxicity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OHaraHighFrequencyToxicitySpec<S> {
    /// Message-to-trade (quote-to-trade) ratio `QTR` (e.g. 24.0).
    pub quote_to_trade_ratio: S,
    /// Sub-millisecond limit order cancelation hazard fraction `phi_cancel` in (0.1, 0.98) (e.g. 0.78).
    pub sub_millisecond_cancel_fraction: S,
    /// Volume-synchronized order flow imbalance ratio `|V_B - V_S| / V` in (0, 1) (e.g. 0.34).
    pub volume_clock_imbalance: S,
    /// Cross-venue latency dispersion `delta_lat_us` (microseconds, e.g. 45.0).
    pub cross_venue_latency_dispersion_us: S,
    /// Displayed top-of-book depth `D_disp` (normalized lots, e.g. 12.0).
    pub displayed_top_depth_lots: S,
}

/// Output metrics for [`evaluate_ohara_high_frequency_quote_to_trade_toxicity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OHaraHighFrequencyToxicityMetrics<S> {
    /// Accessible non-phantom liquidity depth (lots).
    pub accessible_non_phantom_depth_lots: S,
    /// Phantom liquidity fade fraction in (0, 1).
    pub phantom_liquidity_fade_fraction: S,
    /// Strategic HFT adverse selection / latency sniping cost (bps).
    pub strategic_latency_toxicity_bps: S,
    /// Effective institutional Sweep-to-Fill slippage (bps).
    pub institutional_sweep_slippage_bps: S,
}

/// Evaluates the O'Hara (2015) high-frequency market microstructure model.
#[inline(always)]
pub fn evaluate_ohara_high_frequency_quote_to_trade_toxicity<S: Real>(
    spec: &OHaraHighFrequencyToxicitySpec<S>,
) -> OHaraHighFrequencyToxicityMetrics<S> {
    let qtr = spec.quote_to_trade_ratio.max_val(S::from_f64(1.0));
    let phi_c = spec
        .sub_millisecond_cancel_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let vpin = spec
        .volume_clock_imbalance
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let d_lat = spec
        .cross_venue_latency_dispersion_us
        .max_val(S::from_f64(1.0));
    let d_disp = spec.displayed_top_depth_lots.max_val(S::from_f64(0.5));

    // Multi-venue latency dispersion allows HFT quotes to fade when institutional sweeps arrive
    let latency_fade = d_lat / (d_lat + S::from_f64(35.0));
    let qtr_intensity = qtr / (qtr + S::from_f64(15.0));
    let phantom_liquidity_fade_fraction = (S::from_f64(0.55) * phi_c
        + S::from_f64(0.45) * latency_fade * qtr_intensity)
        .min_val(S::from_f64(0.95));

    let accessible_non_phantom_depth_lots = d_disp * (S::one() - phantom_liquidity_fade_fraction);

    let strategic_latency_toxicity_bps = S::from_f64(8.5)
        * vpin
        * (S::one() + S::from_f64(0.025) * qtr)
        * (S::one() + S::from_f64(0.50) * latency_fade);

    let institutional_sweep_slippage_bps = strategic_latency_toxicity_bps
        + S::from_f64(14.0) / (accessible_non_phantom_depth_lots + S::from_f64(1.5));

    OHaraHighFrequencyToxicityMetrics {
        accessible_non_phantom_depth_lots,
        phantom_liquidity_fade_fraction,
        strategic_latency_toxicity_bps,
        institutional_sweep_slippage_bps,
    }
}

/// Input specification for the Hendershott & Menkveld (2014) intermediary inventory
/// price pressure and AR(1) transitory distortion model (`evaluate_hendershott_menkveld_intermediary_price_pressure`).
///
/// Reference: Hendershott, T., & Menkveld, A. J. (2014), "Price pressures,"
/// *Journal of Financial Economics* 114(3), 405–423.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottMenkveldPricePressureSpec<S: Real> {
    /// Specialist / intermediary net inventory imbalance $I_t$ (in $ millions, e.g., `4.50`).
    pub intermediary_inventory_imbalance: S,
    /// Intermediary risk-aversion times fundamental return variance $\gamma_{\text{int}} \sigma_v^2 > 0$ (e.g., `0.0048`).
    pub risk_aversion_fundamental_var: S,
    /// Daily inventory mean-reversion persistence $\phi_{\text{inv}} \in (0.1, 0.98)$ (e.g., `0.72`).
    pub inventory_ar1_persistence: S,
    /// Discount factor / financing rate $r_{\text{disc}} > 0$ (e.g., `0.04`).
    pub daily_discount_rate: S,
}

/// Output metrics for [`evaluate_hendershott_menkveld_intermediary_price_pressure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HendershottMenkveldPricePressureMetrics<S: Real> {
    /// Transitory price pressure distortion $p_t - m_t = -\psi_{\text{HM}} I_t$ in basis points.
    pub transitory_price_pressure_bps: S,
    /// Expected next-day price reversal return $\mathbb{E}_t[p_{t+1} - p_t]$ in basis points.
    pub expected_overnight_reversal_bps: S,
    /// Inventory half-life in trading days $\ln(2) / (-\ln \phi_{\text{inv}})$.
    pub inventory_half_life_days: S,
    /// Liquidity supplier compensation Sharpe ratio from absorbing inventory imbalances.
    pub intermediary_price_pressure_sharpe: S,
}

/// Evaluates the Hendershott & Menkveld (2014) dynamic inventory price-pressure model,
/// deriving the exact multi-day price distortion $p_t - m_t = -\frac{\gamma \sigma^2}{1 + r - \phi_{\text{inv}}} I_t$
/// that market makers use to mean-revert inventory imbalances by attracting opposite-side flow.
#[inline]
pub fn evaluate_hendershott_menkveld_intermediary_price_pressure<S: Real>(
    spec: &HendershottMenkveldPricePressureSpec<S>,
) -> HendershottMenkveldPricePressureMetrics<S> {
    let inv = spec
        .intermediary_inventory_imbalance
        .max_val(S::from_f64(0.05));
    let gam_v = spec
        .risk_aversion_fundamental_var
        .max_val(S::from_f64(1e-5));
    let phi = spec
        .inventory_ar1_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let r_d = spec.daily_discount_rate.max_val(S::from_f64(1e-4));

    let denom = (S::one() + r_d - phi).max_val(S::from_f64(0.01));
    let psi_hm = gam_v / denom;
    let pressure_bps = S::from_f64(100.0) * psi_hm * inv;
    let reversal_bps = pressure_bps * (S::one() - phi);
    let half_life = S::from_f64(std::f64::consts::LN_2) / (-phi.ln()).max_val(S::from_f64(1e-3));
    let sharpe =
        reversal_bps / (S::from_f64(100.0) * gam_v.sqrt() * (S::one() + S::from_f64(0.2) * inv));

    HendershottMenkveldPricePressureMetrics {
        transitory_price_pressure_bps: pressure_bps,
        expected_overnight_reversal_bps: reversal_bps,
        inventory_half_life_days: half_life,
        intermediary_price_pressure_sharpe: sharpe,
    }
}

/// Input specification for the Hasbrouck & Saar (2009) low-latency "fleeting" limit
/// orders and hidden-liquidity search model (`evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity`).
///
/// Reference: Hasbrouck, J., & Saar, G. (2009), "Technology and liquidity provision:
/// The blurring of traditional definitions," *Journal of Financial Markets* 12(2), 143–172.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckSaarFleetingOrdersSpec<S: Real> {
    /// Sub-second order cancellation hazard rate $\lambda_{\text{cancel}} > 0$ (per second, e.g., `4.8`).
    pub fleeting_cancellation_rate: S,
    /// Undisplayed reserve/midpoint liquidity arrival rate $\mu_{\text{hidden}} > 0$ (per second, e.g., `1.6`).
    pub hidden_liquidity_discovery_rate: S,
    /// Displayed limit-order book quoted half-spread $s_{\text{disp}} > 0$ (in bps, e.g., `6.5`).
    pub displayed_half_spread_bps: S,
    /// Algorithmic search urgency / opportunity cost parameter $\kappa_{\text{search}} > 0$ (e.g., `0.42`).
    pub search_urgency_cost: S,
}

/// Output metrics for [`evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HasbrouckSaarFleetingOrdersMetrics<S: Real> {
    /// Fleeting order share (probability that a posted limit order is cancelled within 2 seconds).
    pub fleeting_order_share: S,
    /// Probability of discovering and executing against midpoint hidden liquidity before cancellation.
    pub hidden_liquidity_fill_probability: S,
    /// Cancel-to-fill ratio $\lambda_{\text{cancel}} / \mu_{\text{hidden}}$.
    pub cancel_to_fill_ratio: S,
    /// Expected net execution cost in basis points after fleeting-order midpoint discovery.
    pub net_fleeting_execution_cost_bps: S,
}

/// Evaluates the Hasbrouck & Saar (2009) microstructure model of low-latency "fleeting" orders,
/// showing that rapid limit-order submissions and cancellations act as strategic probes searching
/// for undisplayed liquidity inside the quoted spread rather than traditional patient market making.
#[inline]
pub fn evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity<S: Real>(
    spec: &HasbrouckSaarFleetingOrdersSpec<S>,
) -> HasbrouckSaarFleetingOrdersMetrics<S> {
    let lam_c = spec.fleeting_cancellation_rate.max_val(S::from_f64(0.10));
    let mu_h = spec
        .hidden_liquidity_discovery_rate
        .max_val(S::from_f64(0.05));
    let s_disp = spec.displayed_half_spread_bps.max_val(S::from_f64(0.50));
    let kap_s = spec.search_urgency_cost.max_val(S::from_f64(0.01));

    let tot_rate = lam_c + mu_h;
    let fleeting_sh = (lam_c / tot_rate) * (S::one() - (-S::from_f64(2.0) * tot_rate).exp());
    let fill_prob = mu_h / tot_rate;
    let c2f = lam_c / mu_h;
    let net_cost_bps =
        s_disp * (S::one() - S::from_f64(0.65) * fill_prob) + kap_s * c2f * S::from_f64(0.45);

    HasbrouckSaarFleetingOrdersMetrics {
        fleeting_order_share: fleeting_sh,
        hidden_liquidity_fill_probability: fill_prob,
        cancel_to_fill_ratio: c2f,
        net_fleeting_execution_cost_bps: net_cost_bps,
    }
}
