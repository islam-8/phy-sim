"""
Wireless Channel Model — AWGN + Multi-User Interference
==========================================================
Rayleigh/MIMO fading itself lives in mimo.rayleigh_channel(); this module
adds the noise and interference layers on top of a (precoded) transmission.
"""

import numpy as np


def awgn(signal: np.ndarray, noise_var: float, rng: np.random.RandomState = None) -> np.ndarray:
    """Add complex AWGN with total variance noise_var (split across I/Q)."""
    rng = rng or np.random
    n = (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) * np.sqrt(noise_var / 2)
    return signal + n


def add_interference(signal: np.ndarray, interference_power: float,
                      rng: np.random.RandomState = None) -> np.ndarray:
    """
    Add an independent co-channel interferer at the given power (linear scale,
    relative to the desired signal's unit average power) -- models another
    user transmitting on the same time-frequency resource.
    """
    rng = rng or np.random
    interferer = (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) * np.sqrt(interference_power / 2)
    return signal + interferer


def snr_db_to_noise_var(snr_db: float, signal_power: float = 1.0) -> float:
    """Convert an SNR (dB) to the noise variance needed for a given signal power."""
    snr_linear = 10 ** (snr_db / 10)
    return signal_power / snr_linear
