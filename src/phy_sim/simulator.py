"""End-to-end link simulations built from the modem, the codes and the MIMO precoders.

* :func:`simulate_coded_link` - bit/block error rates of uncoded, Polar and LDPC transmission
  over an AWGN channel as a function of ``Eb/N0``.
* :func:`simulate_mimo_downlink` - bit error rate and sum rate of a multi-user massive MIMO
  downlink with MRT, ZF or regularised-ZF precoding over i.i.d. Rayleigh fading.

Every function takes an explicit ``seed`` and is deterministic for a given seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phy_sim.channel import awgn, ebn0_db_to_noise_var, snr_db_to_noise_var
from phy_sim.ldpc_code import LDPCCode
from phy_sim.mimo import make_precoder, rayleigh_channel, sum_rate
from phy_sim.modulation import QAMModem
from phy_sim.polar_code import PolarCode

SCHEMES = ("uncoded", "polar", "ldpc")


# ---------------------------------------------------------------- coded AWGN link
@dataclass(frozen=True)
class CodedPoint:
    """Result of one ``Eb/N0`` point of :func:`simulate_coded_link`."""

    ebn0_db: float
    ber: float  # information-bit error rate
    bler: float  # block error rate
    bits: int  # information bits simulated
    bit_errors: int
    blocks: int  # blocks simulated (``bits = blocks * K``)
    block_errors: int  # blocks with at least one information-bit error


def simulate_coded_link(
    scheme: str,
    ebn0_db_values,
    M: int = 4,
    N: int = 256,
    K: int = 128,
    batch: int = 500,
    min_bit_errors: int = 300,
    min_block_errors: int = 100,
    max_blocks: int = 40_000,
    seed: int = 0,
    polar_design_ebn0_db: float = 3.0,
    ldpc_max_iter: int = 50,
) -> list[CodedPoint]:
    """Monte-Carlo BER/BLER over AWGN for ``scheme`` in ``SCHEMES``.

    Blocks of ``K`` information bits (coded to ``N`` bits for Polar/LDPC) are mapped to ``M``-QAM.
    Each point runs until at least ``min_bit_errors`` bit errors *and* ``min_block_errors`` block
    errors were seen, or ``max_blocks`` blocks were sent, whichever comes first. Counting failed
    blocks matters for coded links: errors arrive in bursts, so the statistical uncertainty of a
    point is set by the number of failed blocks (about ``1 / sqrt(block_errors)``), not by the
    number of failed bits. ``Eb/N0`` is per *information* bit, so coded and uncoded curves are
    directly comparable.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    rng = np.random.default_rng(seed)
    modem = QAMModem(M)
    if scheme == "polar":
        coder = PolarCode(N, K, design_ebn0_db=polar_design_ebn0_db)
    elif scheme == "ldpc":
        coder = LDPCCode(N, K, seed=seed)
    rate = 1.0 if scheme == "uncoded" else K / N

    points = []
    for ebn0_db in ebn0_db_values:
        noise_var = ebn0_db_to_noise_var(ebn0_db, modem.bits_per_symbol, rate)
        bit_errors = block_errors = blocks = 0
        while blocks < max_blocks and (
            bit_errors < min_bit_errors or block_errors < min_block_errors
        ):
            message = rng.integers(0, 2, size=(batch, K), dtype=np.uint8)
            tx_bits = message if scheme == "uncoded" else coder.encode(message)
            received = awgn(modem.modulate(tx_bits), noise_var, rng)
            if scheme == "uncoded":
                decoded = modem.demodulate_hard(received)
            elif scheme == "polar":
                decoded = coder.decode(modem.llr(received, noise_var))
            else:
                decoded = coder.decode(modem.llr(received, noise_var), max_iter=ldpc_max_iter)
            wrong = decoded != message
            bit_errors += int(wrong.sum())
            block_errors += int(wrong.any(axis=1).sum())
            blocks += batch
        points.append(
            CodedPoint(
                ebn0_db=float(ebn0_db),
                ber=bit_errors / (blocks * K),
                bler=block_errors / blocks,
                bits=blocks * K,
                bit_errors=bit_errors,
                blocks=blocks,
                block_errors=block_errors,
            )
        )
    return points


# ------------------------------------------------------------- massive MIMO downlink
@dataclass(frozen=True)
class MimoResult:
    """Result of :func:`simulate_mimo_downlink` (one entry per SNR point)."""

    precoder: str
    snr_db: np.ndarray
    ber: np.ndarray
    sum_rate: np.ndarray  # bit/s/Hz, averaged over channel realisations


def simulate_mimo_downlink(
    precoder: str,
    snr_db_values,
    n_tx: int = 64,
    n_users: int = 8,
    M: int = 16,
    n_channels: int = 400,
    symbols_per_channel: int = 100,
    seed: int = 0,
) -> MimoResult:
    """BER (uncoded, hard decisions) and sum rate of a multi-user downlink.

    ``snr_db`` is the total transmit power over the noise power at each user. All precoders are
    evaluated on the same channels, bits and noise when called with the same ``seed``.
    """
    rng = np.random.default_rng(seed)
    modem = QAMModem(M)
    H = rayleigh_channel(n_users, n_tx, rng, batch=(n_channels,))
    bits = rng.integers(
        0,
        2,
        size=(n_channels, n_users, symbols_per_channel * modem.bits_per_symbol),
        dtype=np.uint8,
    )
    symbols = modem.modulate(bits)  # (channels, users, symbols)

    ber, rate = [], []
    for snr_db in snr_db_values:
        noise_var = snr_db_to_noise_var(snr_db)
        W = make_precoder(precoder, H, noise_var)
        G = H @ W  # effective channel (channels, users, users)
        received = awgn(G @ symbols, noise_var, rng)
        equalised = received / np.diagonal(G, axis1=-2, axis2=-1)[..., None]
        ber.append(float(np.mean(modem.demodulate_hard(equalised) != bits)))
        rate.append(float(np.mean(sum_rate(G, noise_var))))
    return MimoResult(
        precoder, np.asarray(snr_db_values, dtype=float), np.array(ber), np.array(rate)
    )
