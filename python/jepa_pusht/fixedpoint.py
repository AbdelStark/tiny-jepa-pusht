from jepa_pusht.spec import ACT_MAX, ACT_MIN


def sat_i16(value: int) -> int:
    if value > ACT_MAX:
        return ACT_MAX
    if value < ACT_MIN:
        return ACT_MIN
    return int(value)


def sat_action(value: int) -> int:
    if value > 32767:
        return 32767
    if value < -32767:
        return -32767
    return int(value)


def round_shift(product: int, shift: int) -> int:
    if shift <= 0:
        return int(product)
    rounding = 1 << (shift - 1)
    if product >= 0:
        return (product + rounding) >> shift
    return -(((-product) + rounding) >> shift)


def requantize(acc: int, multiplier: int, shift: int) -> int:
    return sat_i16(round_shift(int(acc) * int(multiplier), int(shift)))


def round_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator >= 0:
        return (numerator + denominator // 2) // denominator
    return -((-numerator + denominator // 2) // denominator)


def isqrt(value: int) -> int:
    if value <= 0:
        return 0
    x = value
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + value // x) // 2
    return x


def pixel_to_act(pixel: int) -> int:
    return sat_i16((int(pixel) - 128) << 8)


def relu(value: int) -> int:
    return value if value > 0 else 0
