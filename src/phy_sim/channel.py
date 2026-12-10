"""Noise helpers for the link simulations.

Fading lives in :mod:`phy_sim.mimo`; this module only provides additive white Gaussian noise
and the SNR bookkeeping that turns ``Eb/N0`` or ``SNR`` in dB into a noise variance.
"""

from __future__ import annotations

import numpy as np


def awgn(signal: np.ndarray, noise_var: float, rng: np.random.Generator) -> np.ndarray:
    """Add circularly-symmetric complex Gaussian noise with total variance ``noise_var``."""
    shape = np.shape(signal)
    noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return signal + noise * np.sqrt(noise_var / 2.0)


def snr_db_to_noise_var(snr_db: float, signal_power: float = 1.0) -> float:
    """Noise variance that gives ``signal_power / noise_var = SNR``."""
    return signal_power / 10.0 ** (snr_db / 10.0)


def ebn0_db_to_noise_var(ebn0_db: float, bits_per_symbol: int, code_rate: float = 1.0) -> float:
    """Total complex noise variance ``N0`` for unit-energy symbols at a given ``Eb/N0``.

    ``Es/N0 = code_rate * bits_per_symbol * Eb/N0`` and ``N0 = 1 / (Es/N0)``.
    """
    es_n0 = code_rate * bits_per_symbol * 10.0 ** (ebn0_db / 10.0)
    return 1.0 / es_n0
