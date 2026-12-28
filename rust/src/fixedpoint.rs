//! Scalar integer primitives. `python/jepa_pusht/fixedpoint.py` is the reference twin.

pub const ACT_MIN: i64 = -32768;
pub const ACT_MAX: i64 = 32767;
pub const ACTION_LIMIT: i64 = 32767;

/// Requantization multipliers are below 2^24 and weights are at most 127 in magnitude,
/// so for any layer with up to 2^16 inputs |acc| < 2^39 and `acc * mult` fits in i64.
pub const MULT_BITS: u32 = 24;
pub const MAX_FAN_IN: usize = 1 << 16;
pub const MAX_SHIFT: i32 = 62;

#[inline]
pub fn sat_i16(value: i64) -> i16 {
    value.clamp(ACT_MIN, ACT_MAX) as i16
}

#[inline]
pub fn sat_action(value: i64) -> i16 {
    value.clamp(-ACTION_LIMIT, ACTION_LIMIT) as i16
}

/// Right shift rounding to nearest, ties away from zero.
#[inline]
pub fn round_shift(value: i64, shift: u32) -> i64 {
    if shift == 0 {
        return value;
    }
    let half = 1i64 << (shift - 1);
    if value >= 0 {
        (value + half) >> shift
    } else {
        -((-value + half) >> shift)
    }
}

#[inline]
pub fn requantize(acc: i64, mult: i32, shift: u32) -> i16 {
    sat_i16(round_shift(acc * i64::from(mult), shift))
}

/// Division rounding to nearest, ties away from zero. `den` must be positive.
#[inline]
pub fn round_div(num: i64, den: i64) -> i64 {
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

/// Floor integer square root.
pub fn isqrt(value: i64) -> i64 {
    if value <= 0 {
        return 0;
    }
    // Newton's method from any start >= sqrt(value) decreases to the floor.
    let mut x = value / 2 + 1;
    let mut y = (x + value / x) / 2;
    while y < x {
        x = y;
        y = (x + value / x) / 2;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_is_symmetric_with_ties_away_from_zero() {
        assert_eq!([3, -3, 1, -1].map(|v| round_shift(v, 1)), [2, -2, 1, -1]);
        assert_eq!([5, -5, 4].map(|v| round_div(v, 2)), [3, -3, 2]);
    }

    #[test]
    fn worst_case_accumulator_does_not_overflow() {
        let acc = (MAX_FAN_IN as i64) * 32768 * 127 + i64::from(i32::MAX);
        assert!(acc.checked_mul((1 << MULT_BITS) - 1).is_some());
        let half = 1i64 << (MAX_SHIFT - 1);
        assert!((acc * ((1 << MULT_BITS) - 1)).checked_add(half).is_some());
        assert_eq!(requantize(acc, (1 << MULT_BITS) - 1, 0), 32767);
        assert_eq!(requantize(-acc, (1 << MULT_BITS) - 1, 0), -32768);
    }

    #[test]
    fn isqrt_is_floor() {
        for v in (0..5000).chain([i64::MAX, (1 << 40) - 1, 1 << 40]) {
            let r = isqrt(v) as i128;
            assert!(r * r <= v as i128 && (r + 1) * (r + 1) > v as i128, "{v}");
        }
    }
}
