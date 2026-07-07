import sys
import os
import itertools
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from polar_code import PolarCode


@pytest.mark.parametrize("N,K", [(4, 4), (4, 2), (8, 4), (8, 8), (16, 8), (16, 16)])
def test_polar_noiseless_exhaustive_or_random(N, K):
    pc = PolarCode(N, K, design_snr_db=2.0)
    rng = np.random.RandomState(0)
    iterator = (itertools.product([0, 1], repeat=K) if 2 ** K <= 256
                else (rng.randint(0, 2, K) for _ in range(200)))
    for bits in iterator:
        u = np.array(bits)
        x = pc.encode(u)
        bpsk = 1 - 2 * x.astype(float)
        noise = rng.normal(0, 0.05, N)
        llr = 2 * (bpsk + noise) / (0.05 ** 2)
        decoded = pc.decode(llr)
        assert np.array_equal(decoded, u)


def test_polar_ber_improves_with_snr():
    pc = PolarCode(256, 128, design_snr_db=2.0)
    rng = np.random.RandomState(1)

    def ber_at(ebn0_db, trials=100):
        rate = 128 / 256
        ebn0 = 10 ** (ebn0_db / 10)
        noise_var = 1 / (2 * rate * ebn0)
        errs, total = 0, 0
        for _ in range(trials):
            info = rng.randint(0, 2, 128)
            x = pc.encode(info)
            bpsk = 1 - 2 * x.astype(float)
            rx = bpsk + rng.normal(0, np.sqrt(noise_var), 256)
            llr = 2 * rx / noise_var
            dec = pc.decode(llr)
            errs += np.sum(dec != info)
            total += 128
        return errs / total

    ber_low = ber_at(0)
    ber_high = ber_at(5)
    assert ber_high < ber_low


def test_frozen_bits_encode_to_zero_contribution():
    pc = PolarCode(16, 8, design_snr_db=2.0)
    info = np.zeros(8, dtype=int)
    x = pc.encode(info)
    assert np.array_equal(x, np.zeros(16, dtype=int))
