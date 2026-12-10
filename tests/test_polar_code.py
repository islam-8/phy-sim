"""Polar codes: transform, reliability ordering (against an exact reference), SC decoding."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from phy_sim.channel import awgn, ebn0_db_to_noise_var
from phy_sim.modulation import QAMModem
from phy_sim.polar_code import PolarCode, bhattacharyya_parameters, polar_transform


def kronecker_generator(n: int) -> np.ndarray:
    f = np.array([[1, 0], [1, 1]], dtype=np.uint8)
    g = np.array([[1]], dtype=np.uint8)
    for _ in range(n):
        g = np.kron(g, f)
    return g


def reference_sc(llr: np.ndarray, frozen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plain recursive SC decoder for one block, without any shortcut nodes."""
    if llr.size == 1:
        bit = 0 if frozen[0] or llr[0] >= 0 else 1
        return np.array([bit], dtype=np.uint8), np.array([bit], dtype=np.uint8)
    half = llr.size // 2
    a, b = llr[:half], llr[half:]
    f = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
    u1, c1 = reference_sc(f, frozen[:half])
    g = b + (1 - 2 * c1.astype(float)) * a
    u2, c2 = reference_sc(g, frozen[half:])
    return np.concatenate([u1, u2]), np.concatenate([c1 ^ c2, c2])


def _in_span(vectors: list[int], target: int) -> bool:
    """Is ``target`` in the GF(2) span of ``vectors`` (bit vectors packed in integers)?"""
    basis: list[int] = []
    for v in vectors:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    for b in basis:
        target = min(target, target ^ b)
    return target == 0


def exact_bec_erasure_probabilities(n_bits: int, eps: float) -> np.ndarray:
    """Erasure probability of every synthesised channel of ``polar_transform``, by enumeration.

    Bit ``i`` is recovered by SC decoding iff its row of ``G`` restricted to the unerased
    coordinates is not in the span of the rows of the later bits.
    """
    G = polar_transform(np.eye(n_bits, dtype=np.uint8))
    probability = np.zeros(n_bits)
    for pattern in itertools.product((0, 1), repeat=n_bits):  # 1 = erased
        weight = float(np.prod([eps if erased else 1 - eps for erased in pattern]))
        kept = [j for j, erased in enumerate(pattern) if not erased]

        def pack(row, kept=kept):
            return int("".join(str(int(row[j])) for j in kept), 2) if kept else 0

        for i in range(n_bits):
            if _in_span([pack(G[j]) for j in range(i + 1, n_bits)], pack(G[i])):
                probability[i] += weight
    return probability


# ----------------------------------------------------------------------- transform
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_transform_equals_kronecker_power(n):
    G = kronecker_generator(n)
    assert np.array_equal(polar_transform(np.eye(2**n, dtype=np.uint8)), G)


def test_transform_is_its_own_inverse():
    rng = np.random.default_rng(0)
    u = rng.integers(0, 2, size=(7, 64), dtype=np.uint8)
    assert np.array_equal(polar_transform(polar_transform(u)), u)


def test_transform_does_not_modify_its_input():
    u = np.ones((2, 8), dtype=np.uint8)
    polar_transform(u)
    assert u.sum() == 16


def test_transform_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        polar_transform(np.zeros(12, dtype=np.uint8))


# ------------------------------------------------------------- reliability ordering
def test_bhattacharyya_recursion_small_case():
    # Hand computation for N = 4, Z0 = 1/2: minus = 3/4, plus = 1/4, then once more.
    assert bhattacharyya_parameters(4, 0.5) == pytest.approx([0.9375, 0.5625, 0.4375, 0.0625])


@pytest.mark.parametrize("eps", [0.1, 0.3, 0.5])
def test_bhattacharyya_matches_exact_erasure_probabilities(eps):
    """The ordering must be the one this encoder/decoder pair actually produces.

    A bit-reversed ordering (the wrong way round) swaps indices 1 and 2 of N = 4 and fails
    this check; it also puts 30 of the 128 information positions of a (256, 128) code in the
    wrong place.
    """
    exact = exact_bec_erasure_probabilities(8, eps)
    assert bhattacharyya_parameters(8, eps) == pytest.approx(exact, abs=1e-12)


def test_information_set_is_sorted_and_consistent_with_mask():
    code = PolarCode(256, 128)
    assert code.info_indices.size == 128
    assert np.all(np.diff(code.info_indices) > 0)
    assert int((~code.frozen_mask).sum()) == 128
    assert not code.frozen_mask[code.info_indices].any()
    # the first channel is the least reliable, the last one the most reliable
    assert code.frozen_mask[0] and not code.frozen_mask[-1]


# ---------------------------------------------------------------------- decoding
@pytest.mark.parametrize("N,K", [(8, 4), (64, 32), (256, 128), (256, 200)])
def test_noiseless_round_trip(N, K):
    code = PolarCode(N, K)
    rng = np.random.default_rng(1)
    message = rng.integers(0, 2, size=(20, K), dtype=np.uint8)
    llr = 8.0 * (1 - 2.0 * code.encode(message))
    assert np.array_equal(code.decode(llr), message)


def test_fast_decoder_equals_plain_successive_cancellation():
    code = PolarCode(64, 32)
    modem = QAMModem(4)
    rng = np.random.default_rng(3)
    noise_var = ebn0_db_to_noise_var(2.0, 2, 0.5)
    message = rng.integers(0, 2, size=(300, 32), dtype=np.uint8)
    received = awgn(modem.modulate(code.encode(message)), noise_var, rng)
    llr = modem.llr(received, noise_var)
    fast = code.decode(llr)
    assert (fast != message).any(), "test needs some decoding errors to be meaningful"
    for row in range(llr.shape[0]):
        u_hat, _ = reference_sc(llr[row], code.frozen_mask)
        assert np.array_equal(fast[row], u_hat[code.info_indices])


def test_batch_shapes():
    code = PolarCode(32, 16)
    message = np.zeros((2, 3, 16), dtype=np.uint8)
    codeword = code.encode(message)
    assert codeword.shape == (2, 3, 32)
    assert code.decode(np.ones((2, 3, 32))).shape == (2, 3, 16)
    assert code.decode(np.ones(32)).shape == (16,)


def test_correct_ordering_beats_the_bit_reversed_ordering():
    """Regression for the original construction bug: its information set was bit-reversed."""
    code = PolarCode(256, 128)
    modem = QAMModem(4)
    n_bits = 8

    def bit_reverse(index: int) -> int:
        return int(format(index, f"0{n_bits}b")[::-1], 2)

    wrong = PolarCode(256, 128)
    wrong.info_indices = np.sort([bit_reverse(int(i)) for i in code.info_indices])
    wrong.frozen_mask = np.ones(256, dtype=bool)
    wrong.frozen_mask[wrong.info_indices] = False
    assert not np.array_equal(wrong.info_indices, code.info_indices)

    noise_var = ebn0_db_to_noise_var(3.5, 2, 0.5)
    errors = {}
    for name, coder in (("right", code), ("wrong", wrong)):
        rng = np.random.default_rng(4)
        message = rng.integers(0, 2, size=(2000, 128), dtype=np.uint8)
        received = awgn(modem.modulate(coder.encode(message)), noise_var, rng)
        errors[name] = np.mean(coder.decode(modem.llr(received, noise_var)) != message)
    assert errors["right"] < 0.2 * errors["wrong"]


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        PolarCode(100, 50)
    with pytest.raises(ValueError):
        PolarCode(64, 0)
    code = PolarCode(16, 8)
    with pytest.raises(ValueError):
        code.encode(np.zeros(7, dtype=np.uint8))
    with pytest.raises(ValueError):
        code.decode(np.zeros(15))
