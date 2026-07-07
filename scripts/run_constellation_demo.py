"""
Deliverable 2: Constellation diagrams before vs after MIMO (ZF/MMSE)
precoding + equalization, showing how the DSP chain cleans up the signal
that was corrupted by Rayleigh fading + multi-user interference.
Saves: results/constellation_before_after.png
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt

from simulator import simulate_mimo_constellation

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
    M = 256
    snr_db = 25
    print(f"Simulating {M}-QAM MIMO link at {snr_db} dB SNR...")
    out = simulate_mimo_constellation(M=M, Nt=64, Nr=64, snr_db=snr_db, precoder='mmse', n_symbols=10000)

    tx = out['tx_symbols']
    rx_before = out['rx_before']
    rx_after = out['rx_after']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    ax.scatter(tx.real, tx.imag, s=2, color=GOLD, alpha=0.6)
    ax.set_title('Ideal Transmitted\nConstellation (256-QAM)', color='white', fontweight='bold')

    ax = axes[1]
    ax.scatter(rx_before.real, rx_before.imag, s=1, color='#E05C5C', alpha=0.35)
    ax.set_title('Received — Before MIMO Processing\n(Rayleigh fading + AWGN, no equalization)',
                 color='white', fontweight='bold')

    ax = axes[2]
    ax.scatter(rx_after.real, rx_after.imag, s=2, color=LIGHT_BLUE, alpha=0.5)
    ax.set_title('Received — After MIMO Processing\n(MMSE precoding + equalization)',
                 color='white', fontweight='bold')

    lim = max(np.max(np.abs(rx_before.real)), np.max(np.abs(rx_before.imag))) * 1.05
    for ax in axes:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel('In-Phase (I)')
        ax.set_ylabel('Quadrature (Q)')
        ax.axhline(0, color=GRID_COLOR, linewidth=0.8)
        ax.axvline(0, color=GRID_COLOR, linewidth=0.8)
        ax.grid(True, alpha=0.25)
        ax.set_aspect('equal')

    fig.suptitle(f'MIMO DSP Chain — Constellation Cleanup (64x64 Rayleigh, SNR={snr_db} dB)',
                 color=GOLD, fontsize=14, fontweight='bold', y=1.03)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'constellation_before_after.png')
    fig.savefig(out_path, dpi=160, bbox_inches='tight', facecolor=NAVY_BG)
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    main()
