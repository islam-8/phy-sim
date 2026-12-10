"""Multi-user massive MIMO downlink: Rayleigh channels, linear precoders and ULA beamforming.

System model
    A base station with ``Nt`` antennas serves ``K`` single-antenna users in the same
    time-frequency resource. With channel ``H`` (``K x Nt``, i.i.d. ``CN(0, 1)``), unit-power
    user symbols ``s`` and a power-normalised precoder ``W`` (``Nt x K``), user ``k`` receives

        y_k = h_k W s + n_k,        n_k ~ CN(0, noise_var),

    where ``||W||_F^2 = power`` is the total transmit power (1 by default), so
    ``snr = power / noise_var`` is the total transmit SNR. Each user divides by its effective
    gain ``G_kk = (H W)_kk``; whatever is left of the other streams is inter-user interference.
    Perfect channel knowledge at the base station is assumed.

All matrix functions broadcast over leading batch dimensions.
"""

from __future__ import annotations

import numpy as np


def rayleigh_channel(
    n_users: int, n_tx: int, rng: np.random.Generator, batch: tuple[int, ...] = ()
) -> np.ndarray:
    """I.i.d. flat Rayleigh channel ``(*batch, n_users, n_tx)`` with unit-variance entries."""
    shape = (*batch, n_users, n_tx)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def _hermitian(a: np.ndarray) -> np.ndarray:
    return np.swapaxes(a.conj(), -1, -2)


# ------------------------------------------------------------------------ precoders
def mrt_precoder(H: np.ndarray) -> np.ndarray:
    """Maximum-ratio transmission (matched filter): ``W = H^H``."""
    return _hermitian(H)


def zf_precoder(H: np.ndarray) -> np.ndarray:
    """Zero-forcing: ``W = H^H (H H^H)^-1``, so that ``H W = I`` before power scaling."""
    hh = _hermitian(H)
    return hh @ np.linalg.inv(H @ hh)


def rzf_precoder(H: np.ndarray, noise_var: float, power: float = 1.0) -> np.ndarray:
    """Regularised ZF (MMSE precoding): ``W = H^H (H H^H + K noise_var / power I)^-1``.

    The regulariser ``K noise_var / power`` is the standard choice for i.i.d. Rayleigh channels.
    It tends to ZF at high SNR and to MRT at low SNR.
    """
    n_users = H.shape[-2]
    hh = _hermitian(H)
    reg = n_users * noise_var / power
    return hh @ np.linalg.inv(H @ hh + reg * np.eye(n_users))


def no_precoder(H: np.ndarray) -> np.ndarray:
    """Baseline without precoding: user ``k``'s stream is sent from antenna ``k`` only."""
    n_users, n_tx = H.shape[-2:]
    selector = np.eye(n_tx, n_users, dtype=H.dtype)
    return np.broadcast_to(selector, (*H.shape[:-2], n_tx, n_users)).copy()


def normalize_power(W: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Scale ``W`` so that ``||W||_F^2 = power`` (per leading batch element)."""
    frobenius_sq = np.sum(np.abs(W) ** 2, axis=(-2, -1), keepdims=True)
    return W * np.sqrt(power / frobenius_sq)


def make_precoder(name: str, H: np.ndarray, noise_var: float, power: float = 1.0) -> np.ndarray:
    """Power-normalised precoder by name: ``'none'``, ``'mrt'``, ``'zf'`` or ``'rzf'``."""
    if name == "none":
        raw = no_precoder(H)
    elif name == "mrt":
        raw = mrt_precoder(H)
    elif name == "zf":
        raw = zf_precoder(H)
    elif name == "rzf":
        raw = rzf_precoder(H, noise_var, power)
    else:
        raise ValueError(f"unknown precoder {name!r}")
    return normalize_power(raw, power)


# ------------------------------------------------------------------- link quality
def sinr(G: np.ndarray, noise_var: float) -> np.ndarray:
    """Per-user SINR from the effective channel ``G = H W`` (``(..., K, K)``)."""
    signal = np.abs(np.diagonal(G, axis1=-2, axis2=-1)) ** 2
    total = np.sum(np.abs(G) ** 2, axis=-1)
    return signal / (total - signal + noise_var)


def sum_rate(G: np.ndarray, noise_var: float) -> np.ndarray:
    """Sum of ``log2(1 + SINR_k)`` over the users, in bit/s/Hz."""
    return np.sum(np.log2(1.0 + sinr(G, noise_var)), axis=-1)


# ---------------------------------------------------------------- ULA beamforming
def steering_matrix(
    n_antennas: int, angles_deg: np.ndarray, spacing_wavelengths: float = 0.5
) -> np.ndarray:
    """Unit-norm ULA steering vectors, one per row: shape ``(n_angles, n_antennas)``."""
    angles = np.deg2rad(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    phase = 2j * np.pi * spacing_wavelengths * np.outer(np.sin(angles), np.arange(n_antennas))
    return np.exp(phase) / np.sqrt(n_antennas)


def steering_vector(
    n_antennas: int, angle_deg: float, spacing_wavelengths: float = 0.5
) -> np.ndarray:
    """Steering vector of a uniform linear array towards ``angle_deg`` (from broadside)."""
    return steering_matrix(n_antennas, angle_deg, spacing_wavelengths)[0]


def beamforming_weights(
    n_antennas: int, steer_angle_deg: float, spacing_wavelengths: float = 0.5
) -> np.ndarray:
    """Matched-filter weights that point the beam at ``steer_angle_deg``."""
    return steering_vector(n_antennas, steer_angle_deg, spacing_wavelengths)


def array_factor(
    weights: np.ndarray, angles_deg: np.ndarray, spacing_wavelengths: float = 0.5
) -> np.ndarray:
    """Power pattern ``|w^H a(theta)|^2``; equals 1 at the steered angle for unit-norm weights."""
    steering = steering_matrix(weights.size, angles_deg, spacing_wavelengths)
    return np.abs(steering @ weights.conj()) ** 2


def half_power_beamwidth_deg(
    n_antennas: int, steer_angle_deg: float = 0.0, spacing_wavelengths: float = 0.5
) -> float:
    """Measured -3 dB width of the main lobe of a beam steered to ``steer_angle_deg``."""
    weights = beamforming_weights(n_antennas, steer_angle_deg, spacing_wavelengths)
    # The lobe is about (2 / (N * spacing)) rad wide at broadside and widens as 1 / cos(angle).
    reach = max(np.rad2deg(3.0 / (n_antennas * spacing_wavelengths * 2.0)), 0.5)
    reach /= max(np.cos(np.deg2rad(steer_angle_deg)), 0.2)
    angles = np.linspace(steer_angle_deg - reach, steer_angle_deg + reach, 8001)
    gain = array_factor(weights, angles, spacing_wavelengths)
    peak = int(np.argmax(gain))
    below = gain < 0.5
    if not below[:peak].any() or not below[peak:].any():
        raise ValueError("main lobe is wider than the search window")
    left = peak - int(np.argmax(below[:peak][::-1]))  # first sample at or above 0.5 going left
    right = peak + int(np.argmax(below[peak:]))  # first sample below 0.5 going right
    left_angle = np.interp(0.5, [gain[left - 1], gain[left]], [angles[left - 1], angles[left]])
    right_angle = np.interp(0.5, [gain[right], gain[right - 1]], [angles[right], angles[right - 1]])
    return float(right_angle - left_angle)
