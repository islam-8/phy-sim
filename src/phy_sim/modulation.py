"""Square QAM with Gray labelling: modulation, hard demodulation and max-log LLRs.

Conventions
-----------
* Constellations are scaled to unit average symbol energy, ``E[|s|^2] = 1``.
* A symbol carries ``bits_per_symbol`` bits. The first half label the in-phase (I)
  amplitude and the second half the quadrature (Q) amplitude, most significant bit first,
  Gray-coded so that neighbouring amplitudes differ in exactly one bit.
* ``noise_var`` is the *total* complex noise variance ``N0 = E[|n|^2]`` (``N0 / 2`` per
  real dimension).
* ``LLR(b) = log P(b = 0 | y) / P(b = 1 | y)``: a positive value means "bit is 0".

All methods accept arrays with any number of leading batch dimensions; the last axis is the
bit (or symbol) axis.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_ORDERS = (4, 16, 64, 256)


class QAMModem:
    """Gray-mapped square M-QAM modem (M = 4, 16, 64 or 256)."""

    def __init__(self, M: int) -> None:
        if M not in SUPPORTED_ORDERS:
            raise ValueError(f"M must be one of {SUPPORTED_ORDERS} (square QAM), got {M}")
        self.M = M
        self.bits_per_symbol = int(np.log2(M))
        self.bits_per_dim = self.bits_per_symbol // 2
        self.side = int(round(np.sqrt(M)))  # amplitude levels per dimension

        raw = np.arange(-(self.side - 1), self.side, 2, dtype=float)
        self.norm = float(np.sqrt(2.0 * np.mean(raw**2)))  # makes E[|s|^2] = 1
        self.levels = raw / self.norm  # ascending amplitudes

        index = np.arange(self.side)
        labels = index ^ (index >> 1)  # Gray label of the level with ascending index i
        shifts = np.arange(self.bits_per_dim - 1, -1, -1)
        self._level_bits = ((labels[:, None] >> shifts) & 1).astype(np.uint8)  # (side, bpd)
        self._label_to_level = np.empty(self.side)
        self._label_to_level[labels] = self.levels
        self._weights = 1 << shifts  # bit group -> integer label

    # ------------------------------------------------------------------ mapping
    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """Map bits (``(..., n_bits)``, ``n_bits`` a multiple of bits_per_symbol) to symbols."""
        bits = np.asarray(bits)
        if bits.shape[-1] % self.bits_per_symbol:
            raise ValueError(
                f"number of bits ({bits.shape[-1]}) is not a multiple of {self.bits_per_symbol}"
            )
        grouped = bits.reshape(*bits.shape[:-1], -1, self.bits_per_symbol)
        half = self.bits_per_dim
        i_label = grouped[..., :half] @ self._weights
        q_label = grouped[..., half:] @ self._weights
        return self._label_to_level[i_label] + 1j * self._label_to_level[q_label]

    def constellation(self) -> np.ndarray:
        """All M constellation points; element ``k`` carries the bits of the integer ``k``."""
        labels = np.arange(self.M)
        shifts = np.arange(self.bits_per_symbol - 1, -1, -1)
        bits = ((labels[:, None] >> shifts) & 1).astype(np.uint8)
        return self.modulate(bits.reshape(-1))

    def _nearest_level(self, component: np.ndarray) -> np.ndarray:
        index = np.rint((component * self.norm + (self.side - 1)) / 2.0).astype(np.intp)
        return np.clip(index, 0, self.side - 1)

    # --------------------------------------------------------------- demodulation
    def demodulate_hard(self, symbols: np.ndarray) -> np.ndarray:
        """Nearest-neighbour decision; returns bits with shape ``(..., n_symbols * b)``."""
        symbols = np.asarray(symbols)
        i_bits = self._level_bits[self._nearest_level(symbols.real)]
        q_bits = self._level_bits[self._nearest_level(symbols.imag)]
        bits = np.concatenate([i_bits, q_bits], axis=-1)
        return bits.reshape(*symbols.shape[:-1], -1)

    def llr(self, symbols: np.ndarray, noise_var: float) -> np.ndarray:
        """Max-log-MAP LLR per bit for a complex AWGN channel with total variance ``noise_var``.

        Each real dimension is an independent PAM channel with noise variance ``N0 / 2``, so
        ``log p(y | s) = -(y - s)^2 / N0`` and ``LLR = (d1 - d0) / N0`` with ``d0``/``d1`` the
        smallest squared distances to a level whose bit is 0/1. Bit 0 is carried by the lower
        amplitude of each dimension, so for QPSK this equals the exact LLR ``-4 a y / N0`` with
        ``a = 1 / sqrt(2)``.
        """
        noise_var = max(float(noise_var), 1e-12)
        symbols = np.asarray(symbols)
        columns = []
        for component in (symbols.real, symbols.imag):
            dist = (component[..., None] - self.levels) ** 2  # (..., n_symbols, side)
            for b in range(self.bits_per_dim):
                ones = self._level_bits[:, b].astype(bool)
                d1 = dist[..., ones].min(axis=-1)
                d0 = dist[..., ~ones].min(axis=-1)
                columns.append((d1 - d0) / noise_var)
        llr = np.stack(columns, axis=-1)  # (..., n_symbols, b): I bits, then Q bits
        return llr.reshape(*symbols.shape[:-1], -1)
