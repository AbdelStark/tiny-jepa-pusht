pub mod fixedpoint;
pub mod format;
pub mod nn;
pub mod pack;
pub mod planner;
pub mod prng;
pub mod sha256;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

pub use format::{load_jepa, parse_jepa, Model};
pub use planner::{plan, PlanResult};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixedpoint::{isqrt, requantize, round_div, round_shift};
    use crate::prng::XorShift64Star;

    #[test]
    fn round_shift_ties_away_from_zero() {
        assert_eq!(round_shift(3, 1), 2);
        assert_eq!(round_shift(-3, 1), -2);
        assert_eq!(round_shift(1, 1), 1);
        assert_eq!(round_shift(-1, 1), -1);
    }

    #[test]
    fn requantize_saturates() {
        assert_eq!(requantize(1_000_000, 1_000_000, 0), 32767);
        assert_eq!(requantize(-1_000_000, 1_000_000, 0), -32768);
    }

    #[test]
    fn round_div_and_isqrt() {
        assert_eq!(round_div(5, 2), 3);
        assert_eq!(round_div(-5, 2), -3);
        assert_eq!(isqrt(0), 0);
        assert_eq!(isqrt(15), 3);
        assert_eq!(isqrt(16), 4);
    }

    #[test]
    fn prng_deterministic() {
        let mut a = XorShift64Star::new(42);
        let mut b = XorShift64Star::new(42);
        for _ in 0..8 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn loads_smoke_fixture_if_present() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../fixtures/smoke.jepa");
        if std::path::Path::new(path).exists() {
            let model = load_jepa(path).expect("smoke fixture should parse");
            assert!(model.header.is_smoke());
            assert_eq!(model.header.latent_dim, 32);
            assert!(model.raw_len * 100 < 72_290_721);
        }
    }
}
