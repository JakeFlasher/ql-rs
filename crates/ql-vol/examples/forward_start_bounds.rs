//! Finite-law model risk for an ATM forward-start call under deterministic carry.
use ql_vol::{CallQuote, CallQuoteSlice, repair_call_quotes};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let slice = |expiry: f64, forward: f64, bands: &[(f64, f64, f64)]| CallQuoteSlice {
        expiry,
        forward,
        quotes: bands
            .iter()
            .map(|&(k, bid, ask)| CallQuote {
                strike: k * forward,
                bid: bid * forward,
                ask: ask * forward,
            })
            .collect(),
    };
    let quotes = [
        slice(
            1.,
            100.,
            &[(0.75, 0.25, 0.25), (1., 0.095, 0.10), (1.25, 0., 0.)],
        ),
        slice(
            2.,
            108.,
            &[(0.8, 0.24, 0.25), (1., 0.145, 0.15), (1.2, 0.065, 0.07)],
        ),
    ];
    println!(
        "S/F cap   widening/F    fitted low    entropy    fitted high     band low    band high"
    );
    for cap in [1.5, 2., 3.] {
        let fit = repair_call_quotes(&quotes, cap)?;
        let (a, b) = (&fit.slices[0], &fit.slices[1]);
        let payoff = |s: f64, t: f64| (t - (b.forward / a.forward) * s).max(0.);
        let bounds = a.payoff_bounds(b, payoff)?;
        // Include all fitted knots so both selected laws are admissible.
        let grid = [0., 0.75, 0.8, 1., 1.2, 1.25, cap];
        let band = quotes[0].payoff_bounds(&quotes[1], &grid, payoff)?;
        assert!(
            band.lower.value <= bounds.lower.value + 1e-9
                && band.upper.value >= bounds.upper.value - 1e-9
        );
        let law = ql_ad::try_entropy_martingale(
            &a.probabilities,
            &b.probabilities,
            &a.normalized_strikes,
            &b.normalized_strikes,
            100,
        )?;
        let mut price = 0.;
        for (&x, row) in a.normalized_strikes.iter().zip(&law.coupling) {
            for (&y, &mass) in b.normalized_strikes.iter().zip(row) {
                price += mass * payoff(x * a.forward, y * b.forward);
            }
        }
        assert!(bounds.lower.value <= price + 1e-9 && price <= bounds.upper.value + 1e-9);
        println!(
            "{cap:7.2}   {:10.6}    {:10.4}    {price:7.4}    {:11.4}    {:9.4}    {:9.4}",
            fit.normalized_widening,
            bounds.lower.value,
            bounds.upper.value,
            band.lower.value,
            band.upper.value
        );
    }
    Ok(())
}
