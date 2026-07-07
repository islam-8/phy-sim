"""
QAM Modulation / Demodulation with Gray Mapping
=================================================
Supports square QAM constellations: 4, 16, 64, 256-QAM.
Implements:
  - Gray-coded bit-to-symbol mapping
  - Hard-decision demodulation
  - Soft-decision LLR computation (max-log approximation), required
    to feed the Polar/LDPC soft decoders.

Convention: symbols are normalized to unit average energy, i.e. E[|s|^2] = 1.
"""

import numpy as np


def _bin_to_gray(n: int) -> int:
    return n ^ (n >> 1)


def _gray_to_bin(g: int) -> int:
    n = g
    shift = 1
    while (g >> shift) != 0:
        n ^= (g >> shift)
        shift += 1
    return n


class QAMModem:
    def __init__(self, M: int):
        if M not in (4, 16, 64, 256):
            raise ValueError("M must be one of 4, 16, 64, 256 (square QAM)")
        self.M = M
        self.bits_per_symbol = int(np.log2(M))
        self.side = int(np.sqrt(M))  # PAM levels per dimension
        self.bits_per_dim = self.bits_per_symbol // 2

        # PAM levels: -(side-1), ..., -1, 1, ..., (side-1)
        levels = np.arange(-(self.side - 1), self.side, 2)
        # Average energy of an M-QAM constellation (2 PAM dims)
        avg_energy = 2 * np.mean(levels ** 2)
        self.norm = np.sqrt(avg_energy)
        self._levels = levels / self.norm

        # Gray-indexed level lookup: gray_index -> amplitude
        gray_order = np.array([_bin_to_gray(i) for i in range(self.side)])
        self._gray_to_level = np.zeros(self.side)
        for i, g in enumerate(gray_order):
            self._gray_to_level[g] = self._levels[i]

    def _bits_to_pam_index(self, bits_dim: np.ndarray) -> np.ndarray:
        """bits_dim: shape (..., bits_per_dim) -> gray index (int)."""
        idx = np.zeros(bits_dim.shape[:-1], dtype=int)
        for b in range(self.bits_per_dim):
            idx = (idx << 1) | bits_dim[..., b]
        return idx

    def modulate(self, bits: np.ndarray) -> np.ndarray:
        """bits: 1D array of 0/1, length multiple of bits_per_symbol."""
        bits = np.asarray(bits).astype(int)
        n_sym = bits.size // self.bits_per_symbol
        bits = bits[: n_sym * self.bits_per_symbol].reshape(n_sym, self.bits_per_symbol)
        half = self.bits_per_dim
        i_bits, q_bits = bits[:, :half], bits[:, half:]
        i_idx = self._bits_to_pam_index(i_bits)
        q_idx = self._bits_to_pam_index(q_bits)
        i_amp = self._gray_to_level[i_idx]
        q_amp = self._gray_to_level[q_idx]
        return i_amp + 1j * q_amp

    def demodulate_hard(self, symbols: np.ndarray) -> np.ndarray:
        """Nearest-neighbor hard decision -> bit array."""
        n_sym = symbols.size
        out_bits = np.zeros((n_sym, self.bits_per_symbol), dtype=int)
        for dim, comp in enumerate((symbols.real, symbols.imag)):
            # nearest gray level
            dists = np.abs(comp[:, None] - self._levels[None, :])
            nearest = np.argmin(dists, axis=1)
            gray_idx = np.array([_bin_to_gray(i) for i in nearest])
            # unpack to bits_per_dim bits, MSB first
            for b in range(self.bits_per_dim - 1, -1, -1):
                col = self.bits_per_dim - 1 - b
                out_bits[:, dim * self.bits_per_dim + col] = (gray_idx >> b) & 1
        return out_bits.reshape(-1)

    def llr(self, symbols: np.ndarray, noise_var: float) -> np.ndarray:
        """
        Max-log-MAP LLR per bit.
        LLR(b) = log( P(b=0|y) / P(b=1|y) )
              ~= (1/2*sigma^2) * [ min_{s: b=1} |y-s|^2 - min_{s: b=0} |y-s|^2 ]
        Returns array of shape (n_sym * bits_per_symbol,)
        """
        noise_var = max(noise_var, 1e-12)
        n_sym = symbols.size
        llrs = np.zeros((n_sym, self.bits_per_symbol))

        for dim, comp in enumerate((symbols.real, symbols.imag)):
            for b in range(self.bits_per_dim):
                bit_col = dim * self.bits_per_dim + b
                shift = self.bits_per_dim - 1 - b
                d0 = np.full(n_sym, np.inf)
                d1 = np.full(n_sym, np.inf)
                for level_idx in range(self.side):
                    gray_idx = _bin_to_gray(level_idx)
                    bit_val = (gray_idx >> shift) & 1
                    dist = (comp - self._levels[level_idx]) ** 2
                    if bit_val == 0:
                        d0 = np.minimum(d0, dist)
                    else:
                        d1 = np.minimum(d1, dist)
                llrs[:, bit_col] = (d1 - d0) / noise_var
        return llrs.reshape(-1)
