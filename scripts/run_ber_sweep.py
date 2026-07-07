"""
Deliverable 1: BER vs SNR curves.
  (a) SISO: Uncoded vs Polar(256,128) vs LDPC(64,32) over 4-QAM/AWGN.
  (b) MIMO: 4x4 Rayleigh with ZF vs MMSE precoding+equalization, 4-QAM.
Saves: results/ber_vs_snr.png
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt

from simulator import simulate_siso_ber, simulate_mimo_ber

ROYAL_BLUE = '#1E3A8A'
GOLD = '#C9A227'
NAVY_BG = '#0B1220'
LIGHT_BLUE = '#5B8DEF'
GRID_COLOR = '#2A3550'

plt.rcParams.update({
    'figure.facecolor': NAVY_BG,
    'axes.facecolor': NAVY_BG,
    'axes.edgecolor': '#4A5578',
    'axes.labelcolor': '#E8ECF7',
    'text.color': '#E8ECF7',
    'xtick.color': '#B8C0D9',
    'ytick.color': '#B8C0D9',
    'grid.color': GRID_COLOR,
    'font.size': 11,
    'font.family': 'DejaVu Sans',
})


def main():
    snr_range = list(range(0, 9, 1))
    print("Simulating SISO uncoded...")
    ber_uncoded = simulate_siso_ber('uncoded', M=256, snr_db_range=snr_range, n_blocks=1000, K=128)
    print("Simulating SISO Polar(256,128)...")
    ber_polar = simulate_siso_ber('polar', M=256, snr_db_range=snr_range, n_blocks=3000, N=256, K=128)
    print("Simulating SISO LDPC(64,32)...")
    ber_ldpc = simulate_siso_ber('ldpc', M=256, snr_db_range=snr_range, n_blocks=1500, N=64, K=32)

    snr_range_mimo = list(range(0, 21, 2))
    print("Simulating 64x64 Massive MIMO ZF...")
    ber_mimo_zf = simulate_mimo_ber(M=256, Nt=64, Nr=64, snr_db_range=snr_range_mimo, precoder='zf', n_symbols=100000)
    print("Simulating 64x64 Massive MIMO MMSE...")
    ber_mimo_mmse = simulate_mimo_ber(M=256, Nt=64, Nr=64, snr_db_range=snr_range_mimo, precoder='mmse', n_symbols=100000)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    ax = axes[0]
    ax.semilogy(snr_range, [ber_uncoded[s] for s in snr_range], 'o-', color='#7A8AB8',
                label='Uncoded (256-QAM)', linewidth=2, markersize=5)
    
    polar_data = [ber_polar[s] if ber_polar[s] > 0 else 1e-5 for s in snr_range]
    ax.semilogy(snr_range, polar_data, 's-', color=GOLD,
                label='Polar (256,128), SC decode', linewidth=2.2, markersize=5)
    
    ax.semilogy(snr_range, [ber_ldpc[s] for s in snr_range], '^-', color=LIGHT_BLUE,
                label='LDPC (64,32), BP decode', linewidth=2.2, markersize=5)
    ax.set_xlabel('Eb/N0 (dB)')
    ax.set_ylabel('Bit Error Rate')
    ax.set_title('Channel Coding: BER vs Eb/N0 (AWGN)', color='white', fontweight='bold')
    ax.legend(facecolor=NAVY_BG, edgecolor=GRID_COLOR, labelcolor='#E8ECF7', fontsize=9)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_ylim(1e-4, 1)

    ax = axes[1]
    ax.semilogy(snr_range_mimo, [ber_mimo_zf[s] for s in snr_range_mimo], 'o-', color=LIGHT_BLUE,
                label='64x64 Massive MIMO — Zero Forcing', linewidth=2.2, markersize=5)
    ax.semilogy(snr_range_mimo, [ber_mimo_mmse[s] for s in snr_range_mimo], 's-', color=GOLD,
                label='64x64 Massive MIMO — MMSE', linewidth=2.2, markersize=5)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Bit Error Rate')
    ax.set_title('Massive MIMO: Precoding Comparison (64x64, Rayleigh)', color='white', fontweight='bold')
    ax.legend(facecolor=NAVY_BG, edgecolor=GRID_COLOR, labelcolor='#E8ECF7', fontsize=9)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_ylim(1e-5, 1)

    fig.suptitle('5G/6G Physical-Layer Link-Level Simulator — BER Performance', color=GOLD,
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'ber_vs_snr.png')
    fig.savefig(out_path, dpi=160, bbox_inches='tight', facecolor=NAVY_BG)
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    main()
