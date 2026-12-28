//! xorshift64* and the fixed-point Gaussian approximation used by CEM.

use crate::fixedpoint::round_div;

const FALLBACK_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
const MUL: u64 = 0x2545_F491_4F6C_DD1D;

pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { FALLBACK_SEED } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(MUL)
    }

    /// Irwin-Hall noise: twelve u16 lanes from three u64 draws, centred, scaled by `std`.
    #[inline]
    pub fn gaussian(&mut self, std: i64) -> i64 {
        let mut total = 0i64;
        for _ in 0..3 {
            let v = self.next_u64();
            total +=
                ((v & 0xFFFF) + ((v >> 16) & 0xFFFF) + ((v >> 32) & 0xFFFF) + (v >> 48)) as i64;
        }
        round_div(std * (total - 6 * 65535), 65536)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_draws_per_coordinate() {
        let mut r = XorShift64Star::new(1);
        assert_eq!(
            [r.next_u64(), r.next_u64(), r.next_u64()],
            [0x47e4ce4b896cdd1d, 0xabcfa6a8e079651d, 0xb9d10d8feb731f57]
        );
        let mut n = XorShift64Star::new(1);
        assert_eq!(n.gaussian(8192), 7391);
        assert_eq!(r.state, n.state);
        assert_eq!([n.gaussian(8192), n.gaussian(8192)], [-10227, 9587]);
    }
}
