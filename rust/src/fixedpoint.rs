pub const ACT_MIN: i32 = -32768;
pub const ACT_MAX: i32 = 32767;
pub const ACTION_MIN: i32 = -32767;
pub const ACTION_MAX: i32 = 32767;

pub fn sat_i16(value: i32) -> i32 {
    if value > ACT_MAX {
        ACT_MAX
    } else if value < ACT_MIN {
        ACT_MIN
    } else {
        value
    }
}

pub fn sat_action(value: i32) -> i32 {
    if value > ACTION_MAX {
        ACTION_MAX
    } else if value < ACTION_MIN {
        ACTION_MIN
    } else {
        value
    }
}

pub fn round_shift(product: i64, shift: u32) -> i64 {
    if shift == 0 {
        return product;
    }
    let rounding = 1i64 << (shift - 1);
    if product >= 0 {
        (product + rounding) >> shift
    } else {
        -(((-product) + rounding) >> shift)
    }
}

pub fn sat_i16_i64(value: i64) -> i32 {
    if value > i64::from(ACT_MAX) {
        ACT_MAX
    } else if value < i64::from(ACT_MIN) {
        ACT_MIN
    } else {
        value as i32
    }
}

pub fn requantize(acc: i64, multiplier: i32, shift: u32) -> i32 {
    sat_i16_i64(round_shift(acc * i64::from(multiplier), shift))
}

pub fn round_div(numerator: i64, denominator: i64) -> i64 {
    if numerator >= 0 {
        (numerator + denominator / 2) / denominator
    } else {
        -(((-numerator) + denominator / 2) / denominator)
    }
}

pub fn isqrt(value: i64) -> i64 {
    if value <= 0 {
        return 0;
    }
    let mut x = value;
    let mut y = (x + 1) / 2;
    while y < x {
        x = y;
        y = (x + value / x) / 2;
    }
    x
}

pub fn pixel_to_act(pixel: u8) -> i32 {
    sat_i16((i32::from(pixel) - 128) << 8)
}

pub fn relu(value: i32) -> i32 {
    if value > 0 {
        value
    } else {
        0
    }
}
