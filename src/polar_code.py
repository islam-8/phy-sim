"""
Polar Codes (Arikan, 2009) — Encoder + Successive Cancellation (SC) Decoder
=============================================================================
Used in 5G NR for control channel coding (3GPP TS 38.212).

Encoding:   x = u . G_N  (mod 2),   G_N = F^{(x) n},  F = [[1,0],[1,1]]
Construction: Bhattacharyya-parameter recursion picks the K most reliable
              bit-channels out of N as information bits; the rest are frozen (=0).
Decoding:   Successive Cancellation in the LOG-LIKELIHOOD-RATIO (LLR) domain
            using the standard f/g recursions (min-sum approximation for f):
              f(a, b) = sign(a) sign(b) min(|a|, |b|)
              g(a, b, u) = b + (1 - 2u) a
"""

import numpy as np


class PolarCode:
    def __init__(self, N: int, K: int, design_snr_db: float = 2.0):
        assert (N & (N - 1) == 0) and N > 0, "N must be a power of 2"
        assert 0 < K <= N
        self.N = N
        self.K = K
        self.n = int(np.log2(N))
        self.frozen_mask, self.info_indices = self._construct(design_snr_db)

    # ---------- Construction (Bhattacharyya-parameter recursion) ----------
    def _construct(self, design_snr_db: float):
        """
        Bhattacharyya parameter Z for a BEC-equivalent channel is a common,
        cheap proxy for reliability ordering used in practice for moderate N.
        Z_0 = exp(-10^(snr_db/10))  (initial channel "erasure-like" parameter)
        Recursion:
          Z(2i)   = 2*Z(i) - Z(i)^2        (upper/worse branch)
          Z(2i+1) = Z(i)^2                 (lower/better branch)
        Lower Z => more reliable => prefer as information bit.
        """
        Z = self._bhattacharyya(design_snr_db)
        order = np.argsort(Z)  # most reliable (smallest Z) first
        info_indices = np.sort(order[: self.K])
        frozen_mask = np.ones(self.N, dtype=bool)
        frozen_mask[info_indices] = False
        return frozen_mask, info_indices

    def _bhattacharyya(self, design_snr_db):
        return self._bhattacharyya_recursive(design_snr_db, self.N)

    def _bhattacharyya_recursive(self, design_snr_db, N):
        if N == 1:
            snr_lin = 10 ** (design_snr_db / 10)
            return np.array([np.exp(-snr_lin)])
        half = self._bhattacharyya_recursive(design_snr_db, N // 2)
        worse = 2 * half - half ** 2
        better = half ** 2
        out = np.empty(N)
        out[: N // 2] = worse
        out[N // 2:] = better
        return out

    # ---------- Encoding ----------
    def encode(self, info_bits: np.ndarray) -> np.ndarray:
        assert info_bits.size == self.K
        u = np.zeros(self.N, dtype=int)
        u[self.info_indices] = info_bits
        return self._polar_transform(u)

    @staticmethod
    def _polar_transform(u: np.ndarray) -> np.ndarray:
        """
        Recursive definition (matches the SC decoder's recursive split):
          Encode(u) = [ Encode(u1 XOR u2) , Encode(u2) ]
        where u1, u2 are the first/second half of u. This ordering must be
        consistent with the SC decoder's f/g recursion, since the SC decoder
        implicitly assumes this exact recursive index structure.
        """
        N = u.size
        if N == 1:
            return u.copy()
        half = N // 2
        u1, u2 = u[:half], u[half:]
        v = (u1 + u2) % 2
        x1 = PolarCode._polar_transform(v)
        x2 = PolarCode._polar_transform(u2)
        return np.concatenate([x1, x2])

    # ---------- SC Decoding (LLR domain, min-sum f/g) ----------
    def decode(self, llr_channel: np.ndarray) -> np.ndarray:
        """
        llr_channel: LLR of each of the N received (coded) bits,
                     LLR = log(P(x=0)/P(x=1)).
        Returns the K decoded information bits.
        """
        u_hat = self._sc_decode(llr_channel, self.frozen_mask)
        return u_hat[self.info_indices]

    def _sc_decode(self, llr_seg: np.ndarray, frozen_seg: np.ndarray) -> np.ndarray:
        """
        Pure-recursion SC decoder (no shared mutable state) — returns the
        length-`length` estimate of u for this sub-block.

        By linearity, x1 XOR x2 = Encode(u1) exactly (x1=Encode(u1 XOR u2),
        x2=Encode(u2)), so the f-branch recovers u1 directly. BUT the g-branch
        cancellation must use Encode(u1_hat) bit-by-bit (the re-encoded
        codeword), not u1_hat itself -- Encode is only the identity at length 1,
        so this re-encoding step is essential for N > 2.
        """
        length = llr_seg.size
        if length == 1:
            if frozen_seg[0]:
                return np.array([0])
            return np.array([0 if llr_seg[0] >= 0 else 1])

        half = length // 2
        a = llr_seg[:half]
        b = llr_seg[half:]

        # Step 1: f-combine -> LLRs for u1 (recovered directly, see docstring).
        llr_f = self._f(a, b)
        u1_hat = self._sc_decode(llr_f, frozen_seg[:half])

        # Re-encode u1_hat to get the actual codeword bits needed for cancellation.
        c1_hat = self._polar_transform(u1_hat)

        # Step 2: g-combine using c1_hat (not u1_hat!) -> LLRs for u2.
        llr_g = self._g(a, b, c1_hat)
        u2_hat = self._sc_decode(llr_g, frozen_seg[half:])

        return np.concatenate([u1_hat, u2_hat])

    @staticmethod
    def _f(a, b):
        # min-sum approximation of: log((1+e^(a+b))/(e^a+e^b))
        return np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))

    @staticmethod
    def _g(a, b, u):
        return b + (1 - 2 * u) * a
