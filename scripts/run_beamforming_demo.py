"""
Deliverable 3: Beamforming pattern — shows how Massive MIMO precoding
directs a narrow beam toward a target user angle while suppressing
energy elsewhere (the core "beamforming" visual promised in the brief).
Saves: results/beam_pattern.png
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import matplotlib.pyplot as plt

from mimo import beamforming_weights, array_factor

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
    n_antennas = 256
    steer_angles = [-45, 0, 30]
    angles = np.linspace(-90, 90, 721)

    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 2, 1, projection='polar')
    colors = [GOLD, LIGHT_BLUE, '#7FE0A0']
    for angle, color in zip(steer_angles, colors):
        w = beamforming_weights(n_antennas, steer_angle_deg=angle)
        gains = array_factor(w, angles)
        gains_db = 10 * np.log10(np.maximum(gains, 1e-6))
        gains_db_clipped = np.clip(gains_db, -40, 0)
        ax1.plot(np.deg2rad(angles), gains_db_clipped + 40, color=color, linewidth=2,
                 label=f'Steered to {angle}°')
    ax1.set_theta_zero_location('N')
    ax1.set_theta_direction(-1)
    ax1.set_thetamin(-90)
    ax1.set_thetamax(90)
    ax1.set_title(f'Extreme Beam Steering Patterns ({n_antennas}-Element ULA)\n(radial = dB, 0–40 dB range)',
                  color='white', fontweight='bold', pad=20)
    ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.25), facecolor=NAVY_BG,
               edgecolor=GRID_COLOR, labelcolor='#E8ECF7', fontsize=9, ncol=3)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    for n_ant, color in zip([16, 64, 256], [LIGHT_BLUE, GOLD, '#7FE0A0']):
        w = beamforming_weights(n_ant, steer_angle_deg=0)
        gains = array_factor(w, angles)
        gains_db = 10 * np.log10(np.maximum(gains, 1e-6))
        ax2.plot(angles, gains_db, color=color, linewidth=2, label=f'{n_ant} antennas')
    ax2.set_xlabel('Angle (degrees)')
    ax2.set_ylabel('Array Gain (dB)')
    ax2.set_title('Massive MIMO Effect: Ultra-Narrow Beams at 256 Antennas',
                   color='white', fontweight='bold')
    ax2.legend(facecolor=NAVY_BG, edgecolor=GRID_COLOR, labelcolor='#E8ECF7', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-45, 5)
    ax2.set_xlim(-90, 90)

    fig.suptitle('Massive MIMO Beamforming — Uniform Linear Array Radiation Pattern',
                 color=GOLD, fontsize=14, fontweight='bold', y=1.03)
    fig.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'beam_pattern.png')
    fig.savefig(out_path, dpi=160, bbox_inches='tight', facecolor=NAVY_BG)
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    main()
