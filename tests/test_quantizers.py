"""R-13, C-3: the NVFP4 quantizer (ADR-0009), on the golden slice and on unit cases.

The golden slice (tests/fixtures/nvfp4-down-proj.safetensors, ADR-0010) is layer 13, expert 130's
down_proj in BF16 from Qwen and in NVFP4 from sambit9238 (max scaling) and NVIDIA (searched scales).
"""

from pathlib import Path

import numpy as np
import pytest

from checkpointsmith import quantizers as q
from checkpointsmith.errors import Failure
from checkpointsmith.lora import bf16_to_f32
from checkpointsmith.shards import Shard

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "nvfp4-down-proj.safetensors"


@pytest.fixture(scope="module")
def golden() -> dict[str, np.ndarray]:
    with Shard(GOLDEN) as shard:
        raw = {name: shard.read(name) for name in shard.tensors}
    result = {"w": bf16_to_f32(np.frombuffer(raw["qwen.weight"], dtype="<u2")).reshape(2048, 512)}
    for side in ("nvidia", "sambit9238"):
        result[f"{side}.weight"] = np.frombuffer(raw[f"{side}.weight"], dtype=np.uint8).reshape(2048, 256)
        result[f"{side}.weight_scale"] = np.frombuffer(raw[f"{side}.weight_scale"], dtype=np.uint8).reshape(2048, 32)
        result[f"{side}.weight_scale_2"] = np.frombuffer(raw[f"{side}.weight_scale_2"], dtype="<f4")
    return result


def test_c3_r13_max_scaling_reproduces_sambit9238_bit_for_bit(golden: dict[str, np.ndarray]) -> None:
    w = golden["w"]
    g = q.nvfp4_global_scale(q.abs_max(w))
    assert g.tobytes() == golden["sambit9238.weight_scale_2"].tobytes()
    codes = q.nvfp4_scales(w, g, q.MAX_SCALING)
    packed, dequantized = q.nvfp4_encode(w, g, codes)
    assert np.array_equal(codes, golden["sambit9238.weight_scale"])  # 100 % of the block scales
    assert np.array_equal(packed, golden["sambit9238.weight"])  # 100 % of the packed bytes
    assert round(q.relative_error(dequantized, w) * 100, 3) == 9.485


def test_c3_r13_the_search_reaches_nvidias_error(golden: dict[str, np.ndarray]) -> None:
    w = golden["w"]
    g = q.nvfp4_global_scale(q.abs_max(w))
    assert g.tobytes() == golden["nvidia.weight_scale_2"].tobytes()
    _, nvidia = q.nvfp4_encode(w, g, golden["nvidia.weight_scale"])
    _, ours = q.nvfp4_encode(w, g, q.nvfp4_scales(w, g, q.CANDIDATES))
    assert round(q.relative_error(nvidia, w) * 100, 3) == 8.127
    assert round(q.relative_error(ours, w) * 100, 3) == 8.127


def test_r13_the_candidates_run_from_0_8_to_1_75_in_steps_of_0_005() -> None:
    assert len(q.CANDIDATES) == 191
    assert q.CANDIDATES[0] == np.float32(0.8) and q.CANDIDATES[-1] == np.float32(1.75)
    assert q.CANDIDATES[40] == np.float32(1)
    assert all(c.dtype == np.float32 for c in q.CANDIDATES)


def test_r13_each_candidate_is_its_decimal_rounded_to_float64_then_to_float32() -> None:
    decimals = [f"{n // 1000}.{n % 1000:03d}" for n in range(800, 1751, 5)]
    assert decimals[0] == "0.800" and decimals[-1] == "1.750"
    assert [c.tobytes() for c in q.CANDIDATES] == [np.float32(float(d)).tobytes() for d in decimals]


# Three blocks of 16 BF16 values (as their bit patterns) and a global scale on which the search's
# float32 arithmetic decides a block's scale (ADR-0009, ADR-0004): summing the squared errors in
# float64 gives [123, 120, 118], summing them from the last value to the first [118, 120, 117].
SEARCH_BLOCKS = [
    "bcf8 bcb2 3d1b bc14 3d23 bcf6 bc7d bc83 bcdd ba6e bc00 bd4e 3afc bcdc 3c4b 3c03",
    "bd33 3a8c bc3c 3c48 bc41 3c15 3d1c 3cb9 3cb6 3c20 3ca0 3b88 3c23 bc13 3bb1 bcb0",
    "3c8a 3bbb 3d03 baa6 bce0 bac1 bd18 bc85 3a32 3d03 ba9d bc4d 3ac2 3cab bcd8 bb31",
]
SEARCH_GLOBAL_SCALE = np.array([0x3826DB6E], dtype=np.uint32).view(np.float32)[0]


def test_r13_the_search_sums_each_blocks_squared_errors_in_float32_in_index_order() -> None:
    w = bf16_to_f32(np.array([[int(x, 16) for x in row.split()] for row in SEARCH_BLOCKS], dtype=np.uint16))
    assert q.nvfp4_scales(w, SEARCH_GLOBAL_SCALE, q.CANDIDATES).ravel().tolist() == [123, 115, 117]


def test_r13_the_scale_target_is_amax_over_6_then_times_the_multiplier() -> None:
    # amax × m / 6 rounds this target to the next code up, 107
    amax = np.array([0x43EC9EA6], dtype=np.uint32).view(np.float32)
    assert q.CANDIDATES[53] == np.float32(1.065)
    assert q._scale_codes(amax, q.CANDIDATES[53], np.float32(1)).tolist() == [106]


@pytest.mark.parametrize(
    ("value", "code"),
    [
        (0.25, 0),  # 0 or 0.5: code 0 is even
        (0.75, 2),  # 0.5 or 1
        (1.25, 2),  # 1 or 1.5
        (1.75, 4),  # 1.5 or 2
        (2.5, 4),  # 2 or 3
        (3.5, 6),  # 3 or 4
        (5.0, 6),  # 4 or 6
        (0.2, 0),
        (0.3, 1),
        (5.5, 7),
        (100.0, 7),
    ],
)
def test_r13_a_tie_between_e2m1_codes_takes_the_even_code(value: float, code: int) -> None:
    # one block of 16 values whose global and block scales are both 1: q is the value itself
    w = np.zeros((1, 16), dtype=np.float32)
    w[0, 0], w[0, 1] = value, -value
    one = np.zeros((1, 1), dtype=np.uint8) + 0x38  # E4M3 1.0
    packed, dequantized = q.nvfp4_encode(w, np.float32(1), one)
    assert packed[0, 0] == code | ((code | 8) << 4)
    assert dequantized[0, 0] == q.E2M1[code] and dequantized[0, 1] == -q.E2M1[code]


def test_r13_the_even_element_goes_into_the_low_nibble() -> None:
    w = np.zeros((1, 16), dtype=np.float32)
    w[0, :4] = [1, 6, -0.5, 0]
    packed, _ = q.nvfp4_encode(w, np.float32(1), np.zeros((1, 1), dtype=np.uint8) + 0x38)
    assert list(packed[0, :2]) == [0x2 | 0x7 << 4, 0x9 | 0x0 << 4]


def nearest_e4m3(x: float) -> int:
    """A reference: the code whose value is nearest, an even code on a tie, at most 448."""
    values = q.e4m3_values(np.arange(127))
    distance = np.abs(values.astype(np.float64) - x)
    best = np.flatnonzero(distance == distance.min())
    return int(best[0] if len(best) == 1 or best[0] % 2 == 0 else best[1])


def test_r13_e4m3_rounds_to_nearest_with_ties_to_even() -> None:
    values = q.e4m3_values(np.arange(127)).astype(np.float64)
    midpoints = (values[:-1] + values[1:]) / 2
    probes = np.concatenate([values, midpoints, midpoints * (1 + 1e-6), midpoints * (1 - 1e-6), [450, 464, 1e6]])
    probes = probes.astype(np.float32)
    expected = [nearest_e4m3(float(x)) for x in probes]
    assert list(q.e4m3_codes(probes)) == expected
    assert q.e4m3_codes(np.array([464, 480, 3.0e38], dtype=np.float32)).tolist() == [0x7E, 0x7E, 0x7E]


def test_r13_the_search_keeps_the_first_candidate_on_a_tie() -> None:
    # with a global scale of 1, the scale codes 59 (1.375) and 60 (1.5) both leave this block a
    # squared error of 1.25, the smallest any candidate reaches; 59 comes from the earlier candidates
    w = np.array([[6, 0.5, 4, 2.5, 2, 5, 2, 0.75, 1, 3, 1.5, 1, 5, 0.75, 0.5, 2.5]], dtype=np.float32)
    errors = {}
    for code in (59, 60):
        _, dequantized = q.nvfp4_encode(w, np.float32(1), np.full((1, 1), code, dtype=np.uint8))
        errors[code] = q.squared_sum(dequantized - w)
    assert errors[59] == errors[60] == 1.25
    assert q.nvfp4_scales(w, np.float32(1), q.CANDIDATES)[0, 0] == 59


def test_r13_a_value_that_is_not_finite_is_refused() -> None:
    w = np.ones((2, 16), dtype=np.float32)
    w[1, 3] = np.nan
    with pytest.raises(Failure, match="NaN or infinite"):
        q.check_finite(w, "w")
    w[1, 3] = np.inf
    with pytest.raises(Failure, match="NaN or infinite"):
        q.check_finite(w, "w")


def test_r13_an_all_zero_tensor_has_no_global_scale() -> None:
    with pytest.raises(Failure, match="value other than zero"):
        q.nvfp4_global_scale(np.float32(0))


def test_c5_the_relative_error_sums_rows_in_index_order_in_float64() -> None:
    w = np.array([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32)
    assert q.squared_sum(w) == 25.0
    # per column first, 1e16 + 1 rounds to 1e16 and 1 + 1 is 2, so the total is 1e16 + 2; a flat
    # sum in row order, or any sum in float32, loses both ones
    w = np.array([[1e8, 1.0], [1.0, 1.0]], dtype=np.float32)
    assert q.squared_sum(w) == 1e16 + 2
    assert q.relative_error(w * np.float32(1.1), w) == pytest.approx(0.1, rel=1e-6)
    assert q.relative_error(np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32)) == 0.0
