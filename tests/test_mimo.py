"""Multi-user massive MIMO: precoder algebra, power, SINR, sum rate, beamforming."""

from __future__ import annotations

import numpy as np
import pytest

from phy_sim import mimo
from phy_sim.simulator import simulate_mimo_downlink


@pytest.fixture(scope="module")
def channels() -> np.ndarray:
    return mimo.rayleigh_channel(8, 64, np.random.default_rng(0), batch=(20,))


def test_channel_statistics():
    H = mimo.rayleigh_channel(8, 64, np.random.default_rng(1), batch=(200,))
    assert H.shape == (200, 8, 64)
    assert np.mean(np.abs(H) ** 2) == pytest.approx(1.0, rel=0.03)
    assert abs(np.mean(H)) < 0.02


@pytest.mark.parametrize("name", ["none", "mrt", "zf", "rzf"])
def test_every_precoder_meets_the_power_constraint(channels, name):
    W = mimo.make_precoder(name, channels, noise_var=0.1, power=2.5)
    assert W.shape == (20, 64, 8)
    assert np.sum(np.abs(W) ** 2, axis=(-2, -1)) == pytest.approx(2.5)


def test_zero_forcing_removes_inter_user_interference(channels):
    G = channels @ mimo.make_precoder("zf", channels, noise_var=0.1)
    off_diagonal = G * (1 - np.eye(8))
    assert np.abs(off_diagonal).max() < 1e-10
    assert np.abs(np.diagonal(G, axis1=-2, axis2=-1)).min() > 0


def test_mrt_leaves_interference(channels):
    G = channels @ mimo.make_precoder("mrt", channels, noise_var=0.1)
    assert (
        np.abs(G * (1 - np.eye(8))).max() > 0.01 * np.abs(np.diagonal(G, axis1=-2, axis2=-1)).max()
    )


def test_rzf_tends_to_zf_at_high_snr_and_to_mrt_at_low_snr(channels):
    def direction(W):
        return W / np.linalg.norm(W, axis=(-2, -1), keepdims=True)

    zf = direction(mimo.make_precoder("zf", channels, 1e-9))
    mrt = direction(mimo.make_precoder("mrt", channels, 1e-9))
    high = direction(mimo.make_precoder("rzf", channels, 1e-9))
    low = direction(mimo.make_precoder("rzf", channels, 1e9))
    assert np.abs(high - zf).max() < 1e-6
    assert np.abs(low - mrt).max() < 1e-6


def test_rzf_regulariser_maximises_the_average_sum_rate():
    """``K noise_var / power`` beats regularisers a few times smaller or larger."""
    H = mimo.rayleigh_channel(8, 16, np.random.default_rng(3), batch=(400,))
    noise_var = 1.0  # 0 dB
    hh = np.swapaxes(H.conj(), -1, -2)
    rates = {}
    for multiplier in (0.25, 0.5, 1.0, 2.0, 4.0):
        W = hh @ np.linalg.inv(H @ hh + multiplier * 8 * noise_var * np.eye(8))
        rates[multiplier] = np.mean(mimo.sum_rate(H @ mimo.normalize_power(W), noise_var))
    assert max(rates, key=rates.get) == 1.0
    library = mimo.make_precoder("rzf", H, noise_var)
    assert np.allclose(library, mimo.normalize_power(hh @ np.linalg.inv(H @ hh + 8 * np.eye(8))))


def test_sinr_and_sum_rate_formula():
    G = np.array([[1.0, 0.5], [0.0, 2.0]], dtype=complex)
    assert mimo.sinr(G, 0.1) == pytest.approx([1 / (0.25 + 0.1), 4 / 0.1])
    assert mimo.sum_rate(G, 0.1) == pytest.approx(np.log2(1 + 1 / 0.35) + np.log2(1 + 40.0))


def test_no_precoder_sends_each_stream_from_its_own_antenna(channels):
    W = mimo.no_precoder(channels)
    assert np.array_equal(W[0, :8, :], np.eye(8))
    assert not W[:, 8:, :].any()


def test_unknown_precoder_is_rejected(channels):
    with pytest.raises(ValueError):
        mimo.make_precoder("magic", channels, 0.1)


# --------------------------------------------------------------- link-level behaviour
def test_precoder_comparison_has_the_textbook_shape():
    snr = [0, 10, 20, 30]
    results = {
        name: simulate_mimo_downlink(name, snr, n_channels=150, symbols_per_channel=60, seed=7)
        for name in ("none", "mrt", "zf", "rzf")
    }
    rate = {name: r.sum_rate for name, r in results.items()}
    ber = {name: r.ber for name, r in results.items()}
    # RZF is at least as good as ZF everywhere, and clearly better at low SNR
    assert np.all(rate["rzf"] >= rate["zf"] - 1e-9)
    assert rate["rzf"][0] > rate["zf"][0]
    # MRT is interference-limited: its rate saturates while ZF keeps growing ~ K log2(SNR)
    assert rate["mrt"][3] - rate["mrt"][2] < 1.5
    assert rate["zf"][3] - rate["zf"][2] > 20
    assert rate["zf"][3] > 2 * rate["mrt"][3]
    # without precoding the users cannot decode anything; ZF/RZF reach very low BER
    assert ber["none"].min() > 0.3
    assert ber["mrt"][3] > 0.02
    assert ber["zf"][2] < 1e-3 and ber["rzf"][2] < 1e-3


# ----------------------------------------------------------------------- beamforming
def test_steering_vectors_have_unit_norm_and_the_beam_peaks_at_the_steered_angle():
    for n in (8, 64):
        a = mimo.steering_vector(n, 20.0)
        assert np.linalg.norm(a) == pytest.approx(1.0)
        w = mimo.beamforming_weights(n, 20.0)
        angles = np.linspace(-90, 90, 3601)
        pattern = mimo.array_factor(w, angles)
        assert angles[np.argmax(pattern)] == pytest.approx(20.0, abs=0.06)
        assert pattern.max() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("n", [16, 64, 256])
@pytest.mark.parametrize("angle", [0.0, 30.0, -45.0])
def test_half_power_beamwidth_matches_array_theory(n, angle):
    # d = lambda/2: HPBW ~ 0.886 * 2 / N rad = 101.5 / N degrees at broadside, / cos(angle) off it
    theory = 101.5 / n / np.cos(np.deg2rad(angle))
    assert mimo.half_power_beamwidth_deg(n, angle) == pytest.approx(theory, rel=0.02)


def test_more_antennas_give_a_narrower_beam():
    widths = [mimo.half_power_beamwidth_deg(n, 0.0) for n in (16, 64, 256)]
    assert widths[0] > widths[1] > widths[2]
    assert widths[0] / widths[2] == pytest.approx(16, rel=0.03)
