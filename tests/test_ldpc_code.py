"""LDPC code: structure of H, systematic encoding, min-sum decoding."""

from __future__ import annotations

import numpy as np
import pytest

from phy_sim.channel import awgn, ebn0_db_to_noise_var
from phy_sim.ldpc_code import LDPCCode
from phy_sim.modulation import QAMModem


@pytest.fixture(scope="module")
def code() -> LDPCCode:
    return LDPCCode(256, 128, seed=0)


def gf2_rank(matrix: np.ndarray) -> int:
    work = matrix.astype(np.uint8).copy()
    rank = 0
    for col in range(work.shape[1]):
        pivot = np.flatnonzero(work[rank:, col])
        if pivot.size == 0:
            continue
        work[[rank, rank + pivot[0]]] = work[[rank + pivot[0], rank]]
        rows = np.flatnonzero(work[:, col])
        rows = rows[rows != rank]
        work[rows] ^= work[rank]
        rank += 1
        if rank == work.shape[0]:
            break
    return rank


# --------------------------------------------------------------------- structure
def test_parity_check_matrix_has_no_empty_rows_or_columns(code):
    """Regression: the original construction left 20 of 32 parity rows entirely zero."""
    assert code.H.shape == (128, 256)
    assert code.H.sum(axis=1).min() >= 1
    assert code.H.sum(axis=0).min() >= 1


def test_degree_distribution_is_regular_enough(code):
    assert set(np.unique(code.H.sum(axis=0))) == {3}
    row_weights = code.H.sum(axis=1)
    assert row_weights.min() >= 5 and row_weights.max() <= 7
    assert row_weights.mean() == pytest.approx(6.0)


def test_parity_check_matrix_has_no_length_four_cycles(code):
    shared = code.H.astype(int) @ code.H.T.astype(int)
    np.fill_diagonal(shared, 0)
    assert shared.max() <= 1


def test_parity_check_matrix_has_full_rank(code):
    assert gf2_rank(code.H) == code.M


def test_same_seed_gives_the_same_code():
    assert np.array_equal(LDPCCode(64, 32, seed=5).H, LDPCCode(64, 32, seed=5).H)
    assert not np.array_equal(LDPCCode(64, 32, seed=5).H, LDPCCode(64, 32, seed=6).H)


# ---------------------------------------------------------------------- encoding
def test_encoder_is_systematic_and_produces_codewords(code):
    rng = np.random.default_rng(0)
    message = rng.integers(0, 2, size=(200, 128), dtype=np.uint8)
    codeword = code.encode(message)
    assert codeword.shape == (200, 256)
    assert np.array_equal(codeword[:, :128], message)
    assert not code.syndrome(codeword).any()


def test_parity_bits_depend_on_the_message(code):
    """Regression: about 22 of 32 parity bits of the original code were constant zero."""
    rng = np.random.default_rng(1)
    parity = code.encode(rng.integers(0, 2, size=(400, 128), dtype=np.uint8))[:, 128:]
    assert (parity.mean(axis=0) > 0.2).all() and (parity.mean(axis=0) < 0.8).all()
    assert code.parity_map.sum(axis=1).min() >= 1


def test_generator_is_orthogonal_to_the_parity_check_matrix(code):
    product = (code.H.astype(int) @ code.G.T.astype(int)) % 2
    assert not product.any()


def test_encoding_is_linear(code):
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, size=(10, 128), dtype=np.uint8)
    b = rng.integers(0, 2, size=(10, 128), dtype=np.uint8)
    assert np.array_equal(code.encode(a ^ b), code.encode(a) ^ code.encode(b))


# ---------------------------------------------------------------------- decoding
def test_noiseless_round_trip(code):
    rng = np.random.default_rng(3)
    message = rng.integers(0, 2, size=(50, 128), dtype=np.uint8)
    llr = 5.0 * (1 - 2.0 * code.encode(message))
    assert np.array_equal(code.decode(llr), message)


def test_corrects_a_few_confident_wrong_bits(code):
    rng = np.random.default_rng(4)
    message = rng.integers(0, 2, size=(40, 128), dtype=np.uint8)
    llr = 6.0 * (1 - 2.0 * code.encode(message))
    for row in range(llr.shape[0]):
        flipped = rng.choice(256, size=4, replace=False)
        llr[row, flipped] *= -0.4  # wrong sign, weak confidence
    assert np.array_equal(code.decode(llr), message)


def test_batched_decoding_equals_block_by_block_decoding(code):
    """The decoder drops finished blocks from its working set; results must not depend on it."""
    modem = QAMModem(4)
    rng = np.random.default_rng(5)
    noise_var = ebn0_db_to_noise_var(2.0, 2, 0.5)
    message = rng.integers(0, 2, size=(40, 128), dtype=np.uint8)
    received = awgn(modem.modulate(code.encode(message)), noise_var, rng)
    llr = modem.llr(received, noise_var)
    batch = code.decode_codeword(llr)
    assert (code.syndrome(batch).any(axis=1)).any() and not code.syndrome(batch).all(axis=1).all()
    for row in range(llr.shape[0]):
        assert np.array_equal(batch[row], code.decode_codeword(llr[row]))


def test_decoder_reduces_errors_on_a_noisy_channel(code):
    modem = QAMModem(4)
    rng = np.random.default_rng(6)
    noise_var = ebn0_db_to_noise_var(3.0, 2, 0.5)
    message = rng.integers(0, 2, size=(400, 128), dtype=np.uint8)
    received = awgn(modem.modulate(code.encode(message)), noise_var, rng)
    raw_errors = np.mean(modem.demodulate_hard(received)[:, :128] != message)
    coded_errors = np.mean(code.decode(modem.llr(received, noise_var)) != message)
    assert coded_errors < 0.05 * raw_errors


def test_invalid_arguments_are_rejected(code):
    with pytest.raises(ValueError):
        LDPCCode(64, 64)
    with pytest.raises(ValueError):
        code.encode(np.zeros(127, dtype=np.uint8))
    with pytest.raises(ValueError):
        code.decode(np.zeros(255))
