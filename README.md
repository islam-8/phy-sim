# 5G/6G Physical-Layer Extreme Link-Level Simulator

A from-scratch Python implementation of a high-fidelity 5G/6G PHY link, combining **Extreme Massive MIMO Beamforming (up to 256-elements)** with **Advanced Channel Coding (Polar / LDPC)** running over high-density **256-QAM** modulation — the core building blocks 3GPP Release 15/16/17 relies on for next-generation downlink data and control channels.

```
[Data Source] → [Polar/LDPC Encoder] → [QAM Modulation] → [MIMO Precoding]
                                                                  │
                                                     [Rayleigh Channel + AWGN + Interference]
                                                                  │
[Data Output] ← [Polar/LDPC Decoder] ← [LLR/Demod] ← [MIMO Equalization]
```

Every algorithm here — Polar SC decoding, LDPC belief propagation, ZF/MMSE
precoding, ULA beamforming — is implemented from first principles in
NumPy/SciPy, not called from a toolbox. That's deliberate: the goal is to
demonstrate the underlying linear algebra and information theory, not just
wire together library calls.

## Why this combination

Massive MIMO beamforming and channel coding are usually taught (and
demoed) separately. In a real 5G/6G stack they're inseparable: the coding
scheme decides what bits get sent, the MIMO layer decides how they get
sent through space. This simulator treats them as one pipeline, which is
what actually ships in a base station.

## Project Structure

```
phy_sim/
├── src/
│   ├── modulation.py     # Gray-coded QAM (4/16/64/256), hard demod, max-log LLR
│   ├── polar_code.py     # Arikan Polar codes: Bhattacharyya construction, SC decoder
│   ├── ldpc_code.py      # Regular LDPC: GF(2) systematic encoding, BP (min-sum) decoder
│   ├── mimo.py           # Rayleigh channel, ZF/MMSE precoding, ULA beamforming
│   ├── channel.py        # AWGN, interference, Eb/N0 helpers
│   └── simulator.py      # End-to-end SISO/MIMO link simulation (BER sweeps)
├── scripts/
│   ├── run_ber_sweep.py            → results/ber_vs_snr.png
│   ├── run_constellation_demo.py   → results/constellation_before_after.png
│   └── run_beamforming_demo.py     → results/beam_pattern.png
├── tests/                # pytest suite (17 tests, all passing)
├── results/              # generated plots
└── requirements.txt
```

## Run it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 scripts/run_constellation_demo.py
python3 scripts/run_beamforming_demo.py
python3 scripts/run_ber_sweep.py
pytest tests/ -v
```

## The Math

### Channel coding

**Polar codes** (3GPP control channel). Encoding is the recursive Kronecker
transform $x = u \cdot G_N$, $G_N = F^{\otimes n}$, $F = \begin{pmatrix}1&0\\1&1\end{pmatrix}$.
Bit-channel reliability is ranked via the Bhattacharyya-parameter recursion
$Z(2i) = 2Z(i) - Z(i)^2$, $Z(2i{+}1) = Z(i)^2$, and the $K$ most reliable
positions carry information bits; the rest are frozen to 0. Decoding is
Successive Cancellation in the log-likelihood-ratio domain:

$$f(a,b) = \mathrm{sign}(a)\,\mathrm{sign}(b)\,\min(|a|,|b|), \qquad g(a,b,\hat{u}) = b + (1-2\hat{u})\,a$$

**LDPC codes** (3GPP data channel). A regular parity-check matrix $H$ is
built via a Gallager-style block construction; the generator $G$ is
obtained via Gaussian elimination over $\mathrm{GF}(2)$ to reach systematic
form $[I_K \mid A^T]$. Decoding is log-domain Belief Propagation
(min-sum check-node update, iterated 20 rounds with early stopping once
$Hx^T \equiv 0$).

### Massive MIMO

Given channel $H \in \mathbb{C}^{N_r \times N_t}$, the **Zero-Forcing**
precoder is $W = H^H (HH^H)^{-1}$ and the **MMSE** precoder is
$W = H^H (HH^H + \tfrac{N_t}{\mathrm{SNR}} I)^{-1}$, each power-normalized
before transmission. At the receiver, the effective channel $H_{\text{eff}} = HW$
is inverted to recover the transmitted streams.

**Beamforming** uses a Uniform Linear Array steering vector
$\mathbf{a}(\theta) = \frac{1}{\sqrt{N}}\left[1, e^{j2\pi d \sin\theta}, \dots, e^{j2\pi d(N-1)\sin\theta}\right]$
($d$ = element spacing in wavelengths); matched-filter weights
$\mathbf{w} = \mathbf{a}(\theta_0)$ steer a beam toward $\theta_0$, and the
array gain pattern is $|\mathbf{w}^H \mathbf{a}(\theta)|^2$.

## Results

- **`ber_vs_snr.png`** — BER vs Eb/N0 for uncoded / Polar(256,128) / LDPC(64,32) over AWGN, and BER vs SNR for extreme 64×64 Massive MIMO under ZF vs MMSE precoding with high-density 256-QAM modulation.
- **`constellation_before_after.png`** — 256-QAM constellation before vs after MIMO precoding + equalization at 25 dB SNR, showing the severe degradation from Rayleigh fading being successfully cleaned up into recoverable spatial clusters via the MMSE pipeline.
- **`beam_pattern.png`** — Extreme ULA beam-steering patterns demonstrating razor-sharp beamforming at multiple angles ($-45^\circ$, $0^\circ$, $30^\circ$) using a 256-element array, illustrating the dramatic narrowing of the main lobe as antenna count scales up ($16 \rightarrow 64 \rightarrow 256$).

## Engineering notes (for anyone reading the code)

The trickiest bug during development was in the Polar SC decoder: the
`g`-branch cancellation term must use the **re-encoded codeword** of the
already-decided `u1_hat` sub-block, not `u1_hat` itself — encoding is only
the identity at length 1, so for any recursion deeper than the base case,
skipping the re-encoding step silently produces a decoder that looks
correct at small block lengths but fails silently at scale. The fix and
reasoning are documented directly in `polar_code.py`.

## Author

Islam Ismail — Telecom & Electronics Engineering, Horus University Egypt.
Built as a from-scratch demonstration of 5G/6G PHY-layer DSP for
research/portfolio purposes, in the spirit of the SENTINEL C-UAS work and
the broader RF/embedded systems track.
