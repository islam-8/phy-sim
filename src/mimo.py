"""
Massive MIMO — Precoding, Beamforming, and Receive Equalization
==================================================================
Implements the linear-algebra core of a downlink multi-antenna link:
  - Rayleigh fading channel matrix generation: H in C^{Nr x Nt}
  - Zero-Forcing (ZF) and MMSE linear precoders (transmit side)
  - Zero-Forcing / MMSE receive equalizers (for the uncoded/precoded link)
  - ULA (Uniform Linear Array) steering-vector beamforming, for the
    classic "beam pattern" visualization (angle-domain, separate from the
    statistical H used in the link simulation).
"""

import numpy as np


def rayleigh_channel(Nr: int, Nt: int, rng: np.random.RandomState = None) -> np.ndarray:
    """Flat-fading i.i.d. complex Gaussian channel matrix, unit variance per entry."""
    rng = rng or np.random
    return (rng.normal(size=(Nr, Nt)) + 1j * rng.normal(size=(Nr, Nt))) / np.sqrt(2)


def zf_precoder(H: np.ndarray) -> np.ndarray:
    """
    Zero-Forcing precoder: W = H^H (H H^H)^{-1}, normalized so that
    each column has unit norm scaling folded into a common power-normalization
    factor (returned separately by the caller as needed).
    Shape: H is (Nr x Nt) -> W is (Nt x Nr).
    """
    Hh = H.conj().T
    return Hh @ np.linalg.inv(H @ Hh)


def mmse_precoder(H: np.ndarray, snr_linear: float) -> np.ndarray:
    """
    MMSE (regularized ZF) precoder: W = H^H (H H^H + (Nt/SNR) I)^{-1}.
    Reduces to ZF as SNR -> infinity.
    """
    Nr, Nt = H.shape
    Hh = H.conj().T
    reg = (Nt / snr_linear) * np.eye(Nr)
    return Hh @ np.linalg.inv(H @ Hh + reg)


def normalize_precoder(W: np.ndarray) -> tuple:
    """Scale W so the total transmit power (Frobenius norm^2) equals Nt (unit avg power/antenna)."""
    Nt = W.shape[0]
    scale = np.sqrt(Nt / np.sum(np.abs(W) ** 2))
    return W * scale, scale


def mmse_equalizer(H: np.ndarray, snr_linear: float) -> np.ndarray:
    """Receive-side MMSE equalizer: G = (H^H H + (1/SNR) I)^{-1} H^H."""
    Nt = H.shape[1]
    Hh = H.conj().T
    reg = (1 / snr_linear) * np.eye(Nt)
    return np.linalg.inv(Hh @ H + reg) @ Hh


def zf_equalizer(H: np.ndarray) -> np.ndarray:
    """Receive-side Zero-Forcing equalizer: G = (H^H H)^{-1} H^H (pseudo-inverse)."""
    return np.linalg.pinv(H)


# ---------------- ULA Beamforming (angle-domain visualization) ----------------

def steering_vector(n_antennas: int, angle_rad: float, spacing_wavelengths: float = 0.5) -> np.ndarray:
    """Steering vector for a Uniform Linear Array (ULA)."""
    idx = np.arange(n_antennas)
    phase = 2j * np.pi * spacing_wavelengths * idx * np.sin(angle_rad)
    return np.exp(phase) / np.sqrt(n_antennas)


def beamforming_weights(n_antennas: int, steer_angle_deg: float, spacing_wavelengths: float = 0.5) -> np.ndarray:
    """
    Matched-filter beamforming weights steering toward steer_angle_deg.
    array_factor() computes |w^H a(theta)|^2 via np.vdot (which conjugates
    the first argument), so passing the steering vector directly here
    (not its conjugate) makes the pattern peak at the intended angle.
    """
    theta = np.deg2rad(steer_angle_deg)
    return steering_vector(n_antennas, theta, spacing_wavelengths)


def array_factor(weights: np.ndarray, angles_deg: np.ndarray, spacing_wavelengths: float = 0.5) -> np.ndarray:
    """
    Compute the array factor (gain pattern, linear scale) of `weights` over a
    sweep of angles. Returns |w^H a(theta)|^2 for each theta.
    """
    n_antennas = weights.size
    gains = np.zeros(angles_deg.size)
    for i, ang in enumerate(angles_deg):
        a = steering_vector(n_antennas, np.deg2rad(ang), spacing_wavelengths)
        gains[i] = np.abs(np.vdot(weights, a)) ** 2
    return gains
