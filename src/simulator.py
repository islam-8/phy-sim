"""
5G/6G Physical-Layer Link-Level Simulator
============================================
Ties together channel coding (Polar/LDPC), QAM modulation, MIMO precoding/
detection, and the wireless channel model into end-to-end BER simulations.
"""

import numpy as np

from modulation import QAMModem
from polar_code import PolarCode
from ldpc_code import LDPCCode
from mimo import (
    rayleigh_channel, zf_precoder, mmse_precoder, normalize_precoder,
    mmse_equalizer, zf_equalizer,
)
from channel import awgn, snr_db_to_noise_var


# ---------------------- SISO link (coding + modulation + AWGN) ----------------------

def simulate_siso_ber(scheme: str, M: int, snr_db_range, n_blocks: int = 200,
                       N: int = 256, K: int = 128, rng_seed: int = 0):
    """
    scheme: 'uncoded', 'polar', or 'ldpc'.
    Returns a dict {snr_db: ber}.
    """
    rng = np.random.RandomState(rng_seed)
    modem = QAMModem(M)
    rate = K / N if scheme != 'uncoded' else 1.0

    if scheme == 'polar':
        coder = PolarCode(N, K, design_snr_db=2.0)
    elif scheme == 'ldpc':
        coder = LDPCCode(N, K, row_weight=6, seed=1)
    elif scheme != 'uncoded':
        raise ValueError("scheme must be 'uncoded', 'polar', or 'ldpc'")

    results = {}
    for snr_db in snr_db_range:
        bit_errs, total_bits = 0, 0
        ebn0_linear = 10 ** (snr_db / 10)
        b = modem.bits_per_symbol
        # Standard Eb/N0 -> noise convention: Es/N0 = rate * b * Eb/N0,
        # and for unit symbol energy, total complex noise variance N0 = 1/(Es/N0).
        noise_var_total = 1.0 / (rate * b * ebn0_linear)
        noise_var_per_dim = noise_var_total / 2.0

        for _ in range(n_blocks):
            if scheme == 'uncoded':
                bits = rng.randint(0, 2, K)
                coded = bits
            else:
                bits = rng.randint(0, 2, K)
                coded = coder.encode(bits)

            symbols = modem.modulate(coded)
            noisy = awgn(symbols, noise_var_total, rng)
            llr = modem.llr(noisy, noise_var_per_dim)

            if scheme == 'uncoded':
                decoded_bits = modem.demodulate_hard(noisy)[: K]
            else:
                decoded_bits = coder.decode(llr)

            bit_errs += np.sum(decoded_bits[:K] != bits)
            total_bits += K
        results[snr_db] = bit_errs / total_bits
    return results


# ---------------------- MIMO link (precoding + Rayleigh + detection) ----------------------

def simulate_mimo_constellation(M: int, Nt: int, Nr: int, snr_db: float,
                                 precoder: str = 'mmse', n_symbols: int = 2000,
                                 rng_seed: int = 0):
    """
    Simulates a MIMO downlink: Nt-antenna precoded transmission of Nt
    independent streams over a Rayleigh channel to an Nr-antenna receiver,
    with linear (ZF or MMSE) precoding at TX and MMSE equalization at RX.

    Returns dict with 'tx_symbols', 'rx_raw' (before MIMO processing, single
    antenna view), and 'rx_equalized' (after full MIMO+precoding pipeline)
    -- all as flat complex arrays suitable for constellation plots.
    """
    rng = np.random.RandomState(rng_seed)
    modem = QAMModem(M)
    snr_linear = 10 ** (snr_db / 10)
    noise_var = 1.0 / snr_linear

    n_bits = n_symbols * modem.bits_per_symbol * Nt
    bits = rng.randint(0, 2, n_bits)
    all_symbols = modem.modulate(bits)
    n_sym_per_stream = all_symbols.size // Nt
    tx_streams = all_symbols[: n_sym_per_stream * Nt].reshape(Nt, n_sym_per_stream)

    H = rayleigh_channel(Nr, Nt, rng)
    if precoder == 'zf':
        W = zf_precoder(H)
    else:
        W = mmse_precoder(H, snr_linear)
    W, _ = normalize_precoder(W)

    precoded = W @ tx_streams  # Nt x n_sym_per_stream (what's actually transmitted)
    rx = H @ precoded          # Nr x n_sym_per_stream
    rx_noisy = awgn(rx, noise_var, rng)

    # Equalize using the EFFECTIVE channel seen by the original streams
    # (H @ W), not H alone -- this is the channel the precoder actually
    # diagonalized, so the receiver must invert that same effective channel.
    H_eff = H @ W
    G = np.linalg.pinv(H_eff)
    rx_equalized = G @ rx_noisy  # Nt x n_sym_per_stream

    # "Before MIMO processing" reference: what a single naive antenna would see
    # (no precoding, no equalization) -- for visual contrast in the report.
    rx_naive = (H @ tx_streams)
    rx_naive = awgn(rx_naive, noise_var, rng)

    return {
        'tx_symbols': tx_streams.flatten(),
        'rx_before': rx_naive.flatten(),
        'rx_after': rx_equalized.flatten(),
        'H': H, 'W': W,
    }


def simulate_mimo_ber(M: int, Nt: int, Nr: int, snr_db_range, precoder: str = 'mmse',
                       n_symbols: int = 3000, rng_seed: int = 0):
    rng = np.random.RandomState(rng_seed)
    modem = QAMModem(M)
    results = {}
    
    n_loops = 50 
    sym_per_loop = n_symbols // n_loops
    
    for snr_db in snr_db_range:
        snr_linear = 10 ** (snr_db / 10)
        noise_var = 1.0 / snr_linear
        total_bit_errs = 0
        total_bits_count = 0

        for _ in range(n_loops):
            n_bits = sym_per_loop * modem.bits_per_symbol * Nt
            bits = rng.randint(0, 2, n_bits)
            all_symbols = modem.modulate(bits)
            n_sym_per_stream = all_symbols.size // Nt
            tx_streams = all_symbols[: n_sym_per_stream * Nt].reshape(Nt, n_sym_per_stream)
            bits = bits[: n_sym_per_stream * Nt * modem.bits_per_symbol]

            H = rayleigh_channel(Nr, Nt, rng)
            W = zf_precoder(H) if precoder == 'zf' else mmse_precoder(H, snr_linear)
            W, _ = normalize_precoder(W)

            precoded = W @ tx_streams
            rx = H @ precoded
            rx_noisy = awgn(rx, noise_var, rng)
            H_eff = H @ W
            G = np.linalg.pinv(H_eff)
            rx_eq = (G @ rx_noisy).flatten()

            decoded_bits = modem.demodulate_hard(rx_eq)
            n_compare = min(decoded_bits.size, bits.size)
            total_bit_errs += np.sum(decoded_bits[:n_compare] != bits[:n_compare])
            total_bits_count += n_compare
            
        results[snr_db] = total_bit_errs / total_bits_count
    return results
