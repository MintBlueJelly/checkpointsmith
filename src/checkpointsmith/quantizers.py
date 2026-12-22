"""The NVFP4 quantizer (ADR-0009) in the arithmetic of ADR-0004.

Every value is computed element-wise in float32, one IEEE 754 operation at a time, so the result is
the same on every host. Rounding to E4M3 and E2M1 is bit arithmetic and comparisons, never a
library cast; the only reduction is the maximum of absolute values after a check that no value is
NaN or infinite. The relative errors that decide C-5's bound are float64 sums in a fixed order.
"""

import numpy as np

from checkpointsmith.errors import Failure

E4M3_MAX_CODE = 0x7E  # 448; 0x7F is NaN
E4M3_MIN_NORMAL = np.float32(0.015625)  # 2**-6
E4M3_SUBNORMAL_STEP = np.float32(0.001953125)  # 2**-9
# Adding 2**23 to a float32 in [0, 2**22) rounds it to an integer, ties to even (IEEE 754).
ROUND_TO_INTEGER = np.float32(8388608)
EXPONENT_F32 = 0x7F800000

# E2M1 magnitudes by code; a value halfway between two codes takes the even code (ADR-0009), so a
# tie at 0.25, 1.25, 2.5 or 5 rounds down and one at 0.75, 1.75 or 3.5 rounds up.
E2M1 = np.zeros(8, dtype=np.float32)
E2M1[:] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
E2M1_UP = [np.float32(0.25), np.float32(1.25), np.float32(2.5), np.float32(5)]  # above these, one code up
E2M1_UP_AT = [np.float32(0.75), np.float32(1.75), np.float32(3.5)]  # from these, one code up

GROUP = 16
NVFP4_MAX = np.float32(6)
NVFP4_GLOBAL = np.float32(6 * 448)
# The search's multipliers m_i = (800 + 5i) / 1000, i = 0 … 190: in float64, rounded to float32, in this order.
CANDIDATES = [np.float32((800 + 5 * i) / 1000) for i in range(191)]
MAX_SCALING = [np.float32(1)]


def check_finite(w: np.ndarray, what: str) -> None:
    """Refuse a float32 array holding NaN or infinity: the maximum below and every comparison assume none."""
    # the exponent bits are all set only for NaN and infinity; the maximum of these non-negative
    # integers is order-independent (ADR-0004)
    if w.size and int(np.max(w.view(np.uint32) & EXPONENT_F32)) == EXPONENT_F32:
        raise Failure(f"{what}: holds a value that is NaN or infinite")


def abs_max(w: np.ndarray) -> np.float32:
    """The largest absolute value of `w`, which `check_finite` has passed."""
    return np.float32(np.max(np.abs(w))) if w.size else np.float32(0)


def to_index(values: np.ndarray, top: int) -> np.ndarray:
    """Integral float32 values in [0, top] as int64; refused outside it, so the cast cannot wrap (ADR-0004)."""
    if values.size and (bool(np.max(values < 0)) or int(np.max(values)) > top):
        raise Failure(f"internal: a rounded value lies outside 0 … {top}")
    return values.astype(np.int64)


def e4m3_codes(x: np.ndarray) -> np.ndarray:
    """Non-negative finite float32 values rounded to E4M3 codes (int64), nearest, ties to even, saturating at 448."""
    bits = x.view(np.uint32).astype(np.int64)
    # normal range: keep 3 of the 23 mantissa bits, rounding the 20 dropped bits to nearest, ties to even
    kept = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20
    exponent = (kept >> 3) - 127 + 7
    normal = exponent * 8 + (kept & 7)
    # subnormal range (below 2**-6): a multiple of 2**-9, which code m stands for as m * 2**-9;
    # 8 * 2**-9 is 2**-6, code 8, so a value that rounds up there gets the smallest normal code
    small = np.where(x < E4M3_MIN_NORMAL, x, np.float32(0)) / E4M3_SUBNORMAL_STEP
    subnormal = to_index((small + ROUND_TO_INTEGER) - ROUND_TO_INTEGER, 8)
    return np.minimum(np.where(x < E4M3_MIN_NORMAL, subnormal, normal), E4M3_MAX_CODE)


def e4m3_values(codes: np.ndarray) -> np.ndarray:
    """The float32 values of non-negative E4M3 codes 0 … 126, exactly."""
    codes = codes.astype(np.uint32)
    exponent, mantissa = codes >> 3, codes & 7
    normal = (((exponent + 120) << 23) | (mantissa << 20)).view(np.float32)
    subnormal = mantissa.astype(np.float32) * E4M3_SUBNORMAL_STEP
    return np.where(exponent == 0, subnormal, normal)


def nvfp4_global_scale(amax: np.float32) -> np.float32:
    """`weight_scale_2`: amax / (6 × 448) in float32; amax is that of every tensor that shares it."""
    if not amax > 0:
        raise Failure("an NVFP4 global scale needs a tensor with a value other than zero")
    return np.float32(amax / NVFP4_GLOBAL)


def _blocks(w: np.ndarray) -> np.ndarray:
    rows, columns = w.shape
    if columns % GROUP:
        raise Failure(f"NVFP4 needs columns in multiples of {GROUP}, not {columns}")
    return w.reshape(rows, columns // GROUP, GROUP)


def _block_amax(blocks: np.ndarray) -> np.ndarray:
    return np.max(np.abs(blocks), axis=2)


def _scale_codes(amax: np.ndarray, multiplier: np.float32, global_scale: np.float32) -> np.ndarray:
    return e4m3_codes(((amax / NVFP4_MAX) * multiplier) / global_scale)


def _e2m1(blocks: np.ndarray, step: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each value's E2M1 code with its sign in bit 3 (uint8), and the value it dequantizes to (float32)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        # a block whose scale rounds to zero stores zeros, as nothing else would dequantize closer
        q = np.where(step > 0, blocks / np.where(step > 0, step, np.float32(1)), np.float32(0))
    magnitude = np.abs(q)
    code = np.zeros(q.shape, dtype=np.uint8)
    for bound in E2M1_UP:
        code += (magnitude > bound).astype(np.uint8)
    for bound in E2M1_UP_AT:
        code += (magnitude >= bound).astype(np.uint8)
    negative = q < 0
    value = E2M1[code]
    with np.errstate(over="ignore"):
        dequantized = np.where(negative, -value, value) * step
    return code | (negative.astype(np.uint8) << 3), dequantized


def nvfp4_scales(w: np.ndarray, global_scale: np.float32, candidates: list[np.float32]) -> np.ndarray:
    """Per block of 16 along the columns, the E4M3 code (uint8) of the candidate with the smallest squared error.

    The error of a block is the sum of its 16 squared errors in index order, in float32; a candidate
    replaces the best so far only if its error is smaller, so a tie keeps the earlier one (ADR-0004).
    """
    blocks = _blocks(w)
    amax = _block_amax(blocks)
    best_codes: np.ndarray | None = None
    best_error = np.zeros(amax.shape, dtype=np.float32)
    for multiplier in candidates:
        codes = _scale_codes(amax, multiplier, global_scale)
        step = (e4m3_values(codes) * global_scale)[..., None]
        _, dequantized = _e2m1(blocks, step)
        with np.errstate(over="ignore", invalid="ignore"):
            diff = dequantized - blocks
            error = diff[..., 0] * diff[..., 0]
            for j in range(1, GROUP):
                error = error + diff[..., j] * diff[..., j]
        if best_codes is None:
            best_codes, best_error = codes, error
        else:
            better = error < best_error
            best_codes = np.where(better, codes, best_codes)
            best_error = np.where(better, error, best_error)
    if best_codes is None:
        raise Failure("internal: the NVFP4 search has no candidate")
    return best_codes.astype(np.uint8)


def nvfp4_encode(w: np.ndarray, global_scale: np.float32, scale_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The packed `weight` (uint8 [rows, columns/2], the even element in the low nibble) and the dequantized values."""
    blocks = _blocks(w)
    step = (e4m3_values(scale_codes) * global_scale)[..., None]
    nibbles, dequantized = _e2m1(blocks, step)
    rows, columns = w.shape
    nibbles = nibbles.reshape(rows, columns)
    return nibbles[:, 0::2] | (nibbles[:, 1::2] << 4), dequantized.reshape(rows, columns)


def squared_sum(a: np.ndarray) -> float:
    """The float64 sum of the squares of a 2-D array: rows added one by one, then the columns, in index order."""
    a = a.astype(np.float64)
    acc = np.zeros(a.shape[1], dtype=np.float64)
    for row in a:
        acc = acc + row * row
    total = 0.0
    for value in acc:
        total += float(value)
    return total


def relative_error(dequantized: np.ndarray, w: np.ndarray) -> float:
    """‖W_q − W‖ / ‖W‖ in float64 (ADR-0009); 0 for an all-zero W, which the quantizer keeps exactly."""
    diff = dequantized.astype(np.float64) - w.astype(np.float64)
    error, norm = squared_sum(diff), squared_sum(w)
    return float(np.sqrt(np.float64(error / norm))) if norm > 0 else 0.0
