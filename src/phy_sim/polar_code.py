"""Polar codes (Arikan, 2009): encoder, reliability ordering and a batched SC decoder.

Encoding
    ``x = u G_N`` over GF(2) with ``G_N = F^{(x)n}`` and ``F = [[1, 0], [1, 1]]`` (no bit
    reversal). Recursively, ``Enc(u1 | u2) = [Enc(u1 ^ u2) | Enc(u2)]``.

Construction
    The ``K`` most reliable of the ``N`` synthesised bit-channels carry information; the rest
    are frozen to 0. Reliability is ranked with the Bhattacharyya-parameter recursion
    ``Z(W-) = 2 Z - Z^2`` and ``Z(W+) = Z^2``. With the recursion above, the *first* half of
    ``u`` sees the "minus" channel and the *second* half the "plus" channel, so the transform
    is applied from the most significant index bit down (see :func:`bhattacharyya_parameters`).

Decoding
    Successive cancellation (SC) in the LLR domain with the min-sum ``f`` function, applied to a
    whole batch of codewords at once. All-frozen sub-blocks return zeros and all-information
    sub-blocks are decided directly from the hard decision (the rate-0 / rate-1 shortcuts of
    simplified SC), which gives exactly the same output as plain SC but is much faster.

This is plain SC decoding: there is no CRC and no list decoding, so it does not reach the
performance of the codes standardised for 5G NR (3GPP TS 38.212).
"""

from __future__ import annotations

import numpy as np


def polar_transform(u: np.ndarray) -> np.ndarray:
    """Return ``u G_N`` over GF(2). Works on ``(..., N)`` arrays; ``N`` must be a power of two."""
    x = np.array(u, dtype=np.uint8, order="C")
    n_bits = x.shape[-1]
    if n_bits < 1 or n_bits & (n_bits - 1):
        raise ValueError(f"length must be a power of two, got {n_bits}")
    half = n_bits // 2
    while half >= 1:
        blocks = x.reshape(*x.shape[:-1], -1, 2, half)  # a view: edits write through to x
        blocks[..., 0, :] ^= blocks[..., 1, :]
        half //= 2
    return x


def bhattacharyya_parameters(n_bits: int, z0: float) -> np.ndarray:
    """Bhattacharyya parameters of the ``N`` synthesised bit-channels (smaller = more reliable).

    Index ``i`` has the binary expansion ``b_1 ... b_n``: the first transform step (most
    significant bit) picks "minus" (``b = 0``, ``Z -> 2Z - Z^2``) or "plus" (``b = 1``,
    ``Z -> Z^2``) on the base channel, the next bit applies to the result, and so on. This is the
    order in which the SC decoder below peels the channels. For a binary erasure channel with
    erasure probability ``eps`` and ``z0 = eps`` the values are exact erasure probabilities.
    """
    stages = int(np.log2(n_bits))
    if 2**stages != n_bits:
        raise ValueError(f"length must be a power of two, got {n_bits}")
    z = np.array([z0], dtype=float)
    for _ in range(stages):
        z = np.stack([2.0 * z - z * z, z * z], axis=-1).reshape(-1)
    return z


class PolarCode:
    """``(N, K)`` polar code designed for BPSK/QPSK over AWGN at ``design_ebn0_db``."""

    def __init__(self, N: int, K: int, design_ebn0_db: float = 3.0) -> None:
        if not 0 < K <= N:
            raise ValueError("need 0 < K <= N")
        self.N = N
        self.K = K
        self.rate = K / N
        # Energy per coded bit over N0 is rate * Eb/N0; z0 = exp(-Ec/N0) for BPSK in AWGN.
        z0 = float(np.exp(-self.rate * 10.0 ** (design_ebn0_db / 10.0)))
        z = bhattacharyya_parameters(N, z0)
        self.info_indices = np.sort(np.argsort(z, kind="stable")[:K])
        self.frozen_mask = np.ones(N, dtype=bool)
        self.frozen_mask[self.info_indices] = False

    # ------------------------------------------------------------------ encoding
    def encode(self, info_bits: np.ndarray) -> np.ndarray:
        """Encode ``(..., K)`` information bits into ``(..., N)`` code bits."""
        info_bits = np.asarray(info_bits, dtype=np.uint8)
        if info_bits.shape[-1] != self.K:
            raise ValueError(f"expected {self.K} information bits, got {info_bits.shape[-1]}")
        u = np.zeros((*info_bits.shape[:-1], self.N), dtype=np.uint8)
        u[..., self.info_indices] = info_bits
        return polar_transform(u)

    # ------------------------------------------------------------------ decoding
    def decode(self, llr: np.ndarray) -> np.ndarray:
        """SC-decode ``(..., N)`` channel LLRs (``log P(x=0)/P(x=1)``) into ``(..., K)`` bits."""
        llr = np.asarray(llr, dtype=float)
        if llr.shape[-1] != self.N:
            raise ValueError(f"expected {self.N} LLRs, got {llr.shape[-1]}")
        u_hat, _ = self._sc(llr.reshape(-1, self.N), self.frozen_mask)
        return u_hat[:, self.info_indices].reshape(*llr.shape[:-1], self.K)

    def _sc(self, llr: np.ndarray, frozen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decode a sub-block; return its ``u`` estimate and the re-encoded codeword bits."""
        batch, length = llr.shape[0], frozen.size
        if frozen.all():
            zeros = np.zeros((batch, length), dtype=np.uint8)
            return zeros, zeros
        if not frozen.any():
            x_hat = (llr < 0).astype(np.uint8)
            return polar_transform(x_hat), x_hat

        half = length // 2
        a, b = llr[:, :half], llr[:, half:]
        u1, c1 = self._sc(self._f(a, b), frozen[:half])
        u2, c2 = self._sc(self._g(a, b, c1), frozen[half:])
        # x = [Enc(u1) ^ Enc(u2) | Enc(u2)]
        return np.concatenate([u1, u2], axis=1), np.concatenate([c1 ^ c2, c2], axis=1)

    @staticmethod
    def _f(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Min-sum approximation of the check-node (XOR) combination."""
        return np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))

    @staticmethod
    def _g(a: np.ndarray, b: np.ndarray, c1: np.ndarray) -> np.ndarray:
        """Variable-node combination given the re-encoded bits ``c1 = Enc(u1_hat)``."""
        return b + np.where(c1 == 1, -a, a)
