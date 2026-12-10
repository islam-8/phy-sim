"""QAM modem: energy, Gray labelling, round trips, LLR scale and agreement with theory."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phy_sim.channel import ebn0_db_to_noise_var
from phy_sim.modulation import SUPPORTED_ORDERS, QAMModem
from phy_sim.simulator import simulate_coded_link


@pytest.mark.parametrize("M", SUPPORTED_ORDERS)
def test_constellation_has_unit_average_energy_and_distinct_points(M):
    points = QAMModem(M).constellation()
    assert points.size == M
    assert np.unique(np.round(points, 9)).size == M
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1.0)


@pytest.mark.parametrize("M", SUPPORTED_ORDERS)
def test_nearest_neighbours_differ_in_exactly_one_bit(M):
    modem = QAMModem(M)
    points = modem.constellation()  # element k carries the bits of the integer k
    distance = np.abs(points[:, None] - points[None, :])
    np.fill_diagonal(distance, np.inf)
    neighbours = np.argwhere(np.isclose(distance, distance.min()))
    assert len(neighbours) > 0
    for a, b in neighbours:
        assert bin(int(a) ^ int(b)).count("1") == 1


@pytest.mark.parametrize("M", SUPPORTED_ORDERS)
def test_noiseless_round_trip_with_batch_dimensions(M):
    modem = QAMModem(M)
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(3, 5, 12 * modem.bits_per_symbol), dtype=np.uint8)
    assert np.array_equal(modem.demodulate_hard(modem.modulate(bits)), bits)


def test_qpsk_llr_matches_closed_form():
    modem = QAMModem(4)
    amplitude = 1 / math.sqrt(2)
    y = np.array([0.30 + 0.10j, -0.20 - 0.50j, 1.4 - 0.9j])
    noise_var = 0.5
    expected = np.stack([y.real, y.imag], axis=-1).reshape(-1) * (-4 * amplitude / noise_var)
    assert modem.llr(y, noise_var) == pytest.approx(expected)


@pytest.mark.parametrize("M", SUPPORTED_ORDERS)
def test_llr_sign_agrees_with_hard_decision(M):
    modem = QAMModem(M)
    rng = np.random.default_rng(1)
    symbols = modem.modulate(rng.integers(0, 2, 400 * modem.bits_per_symbol, dtype=np.uint8))
    noisy = symbols + 0.15 * (
        rng.standard_normal(symbols.size) + 1j * rng.standard_normal(symbols.size)
    )
    hard = modem.demodulate_hard(noisy)
    assert np.array_equal((modem.llr(noisy, 0.1) < 0).astype(np.uint8), hard)


def test_llr_scales_inversely_with_noise_variance():
    modem = QAMModem(16)
    rng = np.random.default_rng(2)
    y = rng.standard_normal(50) + 1j * rng.standard_normal(50)
    assert modem.llr(y, 0.2) == pytest.approx(2 * modem.llr(y, 0.4))


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        QAMModem(8)
    with pytest.raises(ValueError):
        QAMModem(16).modulate(np.zeros(6, dtype=np.uint8))


def _q(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def test_uncoded_qpsk_ber_matches_theory():
    ebn0_db = 4.0
    (point,) = simulate_coded_link(
        "uncoded", [ebn0_db], M=4, K=128, batch=2000, min_bit_errors=4000, seed=1
    )
    theory = _q(math.sqrt(2 * 10 ** (ebn0_db / 10)))
    assert point.ber == pytest.approx(theory, rel=0.06)


def test_uncoded_16qam_ber_matches_nearest_neighbour_theory():
    ebn0_db = 8.0
    (point,) = simulate_coded_link(
        "uncoded", [ebn0_db], M=16, K=128, batch=2000, min_bit_errors=4000, seed=2
    )
    theory = 0.75 * _q(math.sqrt(0.8 * 10 ** (ebn0_db / 10)))  # Gray-coded 16-QAM, tight at 8 dB
    assert point.ber == pytest.approx(theory, rel=0.10)


def test_noise_variance_convention():
    # QPSK, uncoded: Es/N0 = 2 Eb/N0, so N0 = 1 / (2 Eb/N0)
    assert ebn0_db_to_noise_var(0.0, bits_per_symbol=2) == pytest.approx(0.5)
    # rate-1/2 coding halves the energy per symbol available per information bit
    assert ebn0_db_to_noise_var(0.0, bits_per_symbol=2, code_rate=0.5) == pytest.approx(1.0)
