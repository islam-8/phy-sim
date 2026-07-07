import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from ldpc_code import LDPCCode
from modulation import QAMModem
from mimo import (rayleigh_channel, zf_precoder, normalize_precoder,
                   beamforming_weights, array_factor)


def test_ldpc_generator_satisfies_parity_checks():
    ldpc = LDPCCode(64, 32, row_weight=6, seed=1)
    assert np.all((ldpc.H @ ldpc.G.T) % 2 == 0)


def test_ldpc_systematic_encoding():
    ldpc = LDPCCode(64, 32, row_weight=6, seed=1)
    rng = np.random.RandomState(0)
    msg = rng.randint(0, 2, 32)
    x = ldpc.encode(msg)
    assert np.array_equal(x[:32], msg)
    assert np.all((ldpc.H @ x) % 2 == 0)


def test_ldpc_noiseless_decode():
    ldpc = LDPCCode(64, 32, row_weight=6, seed=1)
    rng = np.random.RandomState(2)
    for _ in range(15):
        msg = rng.randint(0, 2, 32)
        x = ldpc.encode(msg)
        bpsk = 1 - 2 * x.astype(float)
        llr = bpsk * 50
        dec = ldpc.decode(llr, n_iter=20)
        assert np.array_equal(dec, msg)


@pytest.mark.parametrize("M", [4, 16, 64, 256])
def test_qam_unit_energy_and_roundtrip(M):
    modem = QAMModem(M)
    rng = np.random.RandomState(0)
    bits = rng.randint(0, 2, modem.bits_per_symbol * 5000)
    syms = modem.modulate(bits)
    assert abs(np.mean(np.abs(syms) ** 2) - 1.0) < 0.05
    rx_bits = modem.demodulate_hard(syms)
    assert np.array_equal(bits[:rx_bits.size], rx_bits)


def test_zf_precoder_diagonalizes_channel():
    rng = np.random.RandomState(0)
    H = rayleigh_channel(4, 4, rng)
    W = zf_precoder(H)
    W, _ = normalize_precoder(W)
    effective = H @ W
    off_diag = effective - np.diag(np.diag(effective))
    assert np.max(np.abs(off_diag)) < 1e-9


def test_beamforming_peaks_at_steering_angle():
    for angle in [-60, -20, 0, 15, 50]:
        w = beamforming_weights(16, steer_angle_deg=angle)
        sweep = np.linspace(-90, 90, 361)
        gains = array_factor(w, sweep)
        peak_angle = sweep[np.argmax(gains)]
        assert abs(peak_angle - angle) < 1.0
