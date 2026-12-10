"""End-to-end simulations: determinism, coding gain and sanity of the reported numbers."""

from __future__ import annotations

import numpy as np
import pytest

from phy_sim.simulator import SCHEMES, simulate_coded_link, simulate_mimo_downlink


def test_coded_simulation_is_deterministic_for_a_seed():
    a = simulate_coded_link("polar", [3.0], max_blocks=1000, min_bit_errors=10**9, seed=3)
    b = simulate_coded_link("polar", [3.0], max_blocks=1000, min_bit_errors=10**9, seed=3)
    c = simulate_coded_link("polar", [3.0], max_blocks=1000, min_bit_errors=10**9, seed=4)
    assert a == b
    assert a != c


def test_mimo_simulation_is_deterministic_for_a_seed():
    a = simulate_mimo_downlink("zf", [5, 10], n_channels=20, symbols_per_channel=20, seed=1)
    b = simulate_mimo_downlink("zf", [5, 10], n_channels=20, symbols_per_channel=20, seed=1)
    assert np.array_equal(a.ber, b.ber) and np.array_equal(a.sum_rate, b.sum_rate)


@pytest.mark.parametrize("scheme", ["polar", "ldpc"])
def test_coding_gain_over_uncoded_transmission(scheme):
    kwargs = {"max_blocks": 4000, "min_bit_errors": 10**9, "seed": 11}
    (coded,) = simulate_coded_link(scheme, [3.5], **kwargs)
    (uncoded,) = simulate_coded_link("uncoded", [3.5], **kwargs)
    # uncoded QPSK has BER ~ 1.7e-2 at 3.5 dB; a rate-1/2 length-256 code is far below that
    assert uncoded.ber > 1e-2
    assert coded.ber < 0.1 * uncoded.ber


def test_coded_ber_stays_near_the_reference_values():
    """Regression anchors for (256, 128) QPSK at Eb/N0 = 3 dB (rate-1/2 energy accounting).

    A 3 dB error in the Eb/N0 bookkeeping (e.g. forgetting the code rate) moves either value
    by roughly a decade and fails this test.
    """
    kwargs = {"max_blocks": 4000, "min_bit_errors": 10**9, "seed": 21}
    (polar,) = simulate_coded_link("polar", [3.0], **kwargs)
    (ldpc,) = simulate_coded_link("ldpc", [3.0], **kwargs)
    assert 1.2e-3 < polar.ber < 6e-3
    assert 1e-4 < ldpc.ber < 1.2e-3


@pytest.mark.parametrize("scheme", SCHEMES)
def test_ber_decreases_with_ebn0(scheme):
    points = simulate_coded_link(
        scheme, [1.0, 2.0, 3.0, 4.0], max_blocks=3000, min_bit_errors=10**9, seed=5
    )
    ber = [p.ber for p in points]
    assert all(later <= earlier for earlier, later in zip(ber, ber[1:], strict=False))
    assert ber[0] > ber[-1]


def test_block_error_rate_is_at_least_the_bit_error_rate_over_the_block_length():
    (point,) = simulate_coded_link("polar", [2.0], max_blocks=2000, min_bit_errors=10**9, seed=2)
    assert point.bler >= point.ber
    assert point.bler <= 1.0
    assert point.bits == 2000 * 128


def test_simulation_stops_after_enough_errors():
    (point,) = simulate_coded_link("uncoded", [0.0], batch=100, min_bit_errors=500, seed=1)
    assert 500 <= point.bit_errors < 500 + 100 * 128
    assert point.bits < 40_000 * 128


def test_simulation_keeps_going_until_enough_blocks_failed():
    """Bit errors come in bursts, so the stopping rule also counts failed blocks."""
    kwargs = {"batch": 100, "min_bit_errors": 1, "max_blocks": 40_000, "seed": 8}
    (by_bits,) = simulate_coded_link("polar", [3.0], min_block_errors=0, **kwargs)
    (by_blocks,) = simulate_coded_link("polar", [3.0], min_block_errors=30, **kwargs)
    assert by_bits.blocks == 100  # one batch already holds a bit error
    assert by_blocks.block_errors >= 30
    assert by_blocks.blocks > by_bits.blocks


def test_point_counts_are_consistent():
    (point,) = simulate_coded_link("ldpc", [2.5], max_blocks=1500, min_bit_errors=10**9, seed=6)
    assert point.blocks == 1500 and point.bits == point.blocks * 128
    assert point.bler == point.block_errors / point.blocks
    assert point.ber == point.bit_errors / point.bits
    assert point.block_errors <= point.bit_errors  # every failed block has at least one bad bit


def test_invalid_scheme_is_rejected():
    with pytest.raises(ValueError):
        simulate_coded_link("turbo", [1.0])


def test_mimo_result_shapes_and_ranges():
    result = simulate_mimo_downlink("rzf", [0, 10, 20], n_channels=10, symbols_per_channel=10)
    assert result.precoder == "rzf"
    assert result.snr_db.shape == result.ber.shape == result.sum_rate.shape == (3,)
    assert np.all((result.ber >= 0) & (result.ber <= 1))
    assert np.all(np.diff(result.sum_rate) > 0)
