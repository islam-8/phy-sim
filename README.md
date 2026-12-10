# phy-sim

[![CI](https://github.com/islam-8/phy-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/islam-8/phy-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

**A link-level physical-layer simulator in plain NumPy.** Gray-mapped QAM with soft demodulation,
Polar and LDPC channel coding, and multi-user massive-MIMO precoding, implemented from first
principles (no signal-processing toolbox) and checked against closed-form theory or exact
enumeration.

Modulation, coding and multi-antenna processing are usually taught and demonstrated separately.
Here they share one set of conventions (symbol energy, noise variance, Eb/N0, LLR sign), so the
effect of each block can be measured end to end instead of asserted. It is a learning and
research reference, not a standards-compliant PHY: see [Scope and limitations](#scope-and-limitations).

| Block | What is implemented |
|---|---|
| `modulation` | Gray square QAM (4 / 16 / 64 / 256), hard decision, max-log LLRs, any batch shape |
| `polar_code` | Arikan polar code, Bhattacharyya reliability ranking, batched successive-cancellation decoder |
| `ldpc_code` | PEG-constructed (3,6)-regular code, systematic GF(2) encoder, batched normalised min-sum decoder |
| `mimo` | i.i.d. Rayleigh downlink, MRT / ZF / regularised-ZF precoding, sum rate, ULA beamforming |
| `channel`, `simulator` | AWGN and Eb/N0 bookkeeping; seeded Monte-Carlo BER/BLER and MIMO sweeps |

## Quick start

```bash
git clone https://github.com/islam-8/phy-sim.git && cd phy-sim
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 95 tests, about 10 s
python scripts/run_ber_sweep.py --quick  # smoke run into results/quick/; the full sweep takes minutes
```

```python
import numpy as np
from phy_sim import PolarCode, QAMModem
from phy_sim.channel import awgn, ebn0_db_to_noise_var

rng = np.random.default_rng(1)
modem, code = QAMModem(4), PolarCode(256, 128)
bits = rng.integers(0, 2, (1000, 128), dtype=np.uint8)

noise_var = ebn0_db_to_noise_var(4.0, modem.bits_per_symbol, code_rate=0.5)
received = awgn(modem.modulate(code.encode(bits)), noise_var, rng)
decoded = code.decode(modem.llr(received, noise_var))
print("failed blocks:", np.any(decoded != bits, axis=1).sum(), "of 1000")
```

## Results

Every figure and table below is produced by a script in [`scripts/`](scripts) with a fixed seed;
the raw numbers are in [`results/`](results). `python scripts/summarize_results.py` prints the
tables.

### Channel coding over AWGN

![BER and BLER of uncoded, polar and LDPC QPSK](results/ber_coded_awgn.png)

Rate-1/2 codes of length 256 with QPSK. The uncoded curve sits on the theoretical
$Q(\sqrt{2E_b/N_0})$. Hollow markers rest on fewer than 100 error events; points with fewer than 10
are not drawn.

| Scheme | Eb/N0 at BER 10⁻³ | Eb/N0 at BLER 10⁻² | Eb/N0 at BLER 10⁻³ |
|---|---:|---:|---:|
| Uncoded QPSK (theory) | 6.8 dB | n/a | n/a |
| Polar SC (256,128) | 3.3 dB | 3.2 dB | 4.0 dB |
| LDPC min-sum (256,128) | 2.8 dB | 2.9 dB | 3.4 dB |

Both codes buy 3.5 to 4 dB at BER 10⁻³. The LDPC code is 0.3 to 0.6 dB ahead of the polar code
here; the polar decoder is plain SC, without the CRC-aided list decoding that 5G NR uses.

### Massive-MIMO downlink

![Sum rate and BER for MRT, ZF and RZF precoding](results/mimo_downlink.png)

64 base-station antennas serve 8 single-antenna users, 16-QAM, i.i.d. Rayleigh fading, perfect
channel knowledge. SNR is total transmit power over noise power at each user.

| Precoder | Sum rate @ 10 dB | Sum rate @ 20 dB | BER @ 10 dB | BER @ 20 dB |
|---|---:|---:|---:|---:|
| No precoding | 1.5 | 1.6 | 4.4e-01 | 4.3e-01 |
| MRT | 26.2 | 27.3 | 7.6e-02 | 6.7e-02 |
| ZF | 49.2 | 75.6 | 6.8e-05 | 0 |
| RZF | 49.2 | 75.6 | 6.8e-05 | 0 |

Sum rate in bit/s/Hz. "0" means no error among the 8 × 10⁶ simulated bits. MRT saturates because
it is interference-limited; ZF removes inter-user interference, so its sum rate keeps growing
with SNR. With 8 users on 64 antennas the channel is well conditioned and RZF is
indistinguishable from ZF at these SNRs. The closed form agrees: the ZF SINR per user is about
$(N_t-K)/K \cdot \mathrm{SNR}$, which gives $8\log_2(1+7\cdot100)=75.6$ bit/s/Hz at 20 dB.

![Received 16-QAM without and with RZF precoding](results/constellation_before_after.png)

### Beamforming

![Beam patterns of half-wavelength uniform linear arrays](results/beam_pattern.png)

Matched-filter weights on a half-wavelength uniform linear array. The measured half-power
beamwidth shrinks as 1/N (6.8°, 1.7°, 0.4° for 16, 64 and 256 elements at 20°) and widens as
1/cos θ away from broadside; the first sidelobe stays near −13.3 dB for uniform weights.

## Conventions

* **QAM.** Unit average symbol energy. A symbol's bits are `[I bits | Q bits]`, most significant
  bit first, Gray-coded per dimension. `llr = log P(b=0) / P(b=1)`, so a positive value means
  "bit is 0". `noise_var` is always the *total* complex noise variance $N_0$.
* **Eb/N0** is per *information* bit: `noise_var = 1 / (rate * bits_per_symbol * Eb/N0)`, so
  coded and uncoded curves are directly comparable.
* **Polar.** $x = uG_N$ with $G_N = F^{\otimes n}$, $F = \begin{pmatrix}1&0\\1&1\end{pmatrix}$, no bit
  reversal. Reliability uses the Bhattacharyya recursion $Z(W^-) = 2Z - Z^2$, $Z(W^+) = Z^2$ with
  the first transform on the most significant index bit, which is the order in which the SC
  decoder peels the channels. Decoding is successive cancellation with min-sum `f` and exact
  `g`, run on whole batches and with rate-0 / rate-1 shortcuts that give the same output as plain SC.
* **LDPC.** The parity-check matrix comes from progressive edge growth (column weight 3, lowest-degree
  check first), which avoids short cycles. Gauss–Jordan elimination over GF(2) gives a systematic
  encoder $[I \mid A^T]$ while keeping $H$ sparse. Decoding is normalised min-sum
  ($\alpha = 0.8$, up to 50 iterations, early stop on a zero syndrome).
* **MIMO.** $y = HWs + n$ with $H \in \mathbb{C}^{K \times N_t}$, $\|W\|_F^2 = 1$, and each user
  divides by its own effective gain. MRT $W \propto H^H$, ZF $W \propto H^H(HH^H)^{-1}$, RZF
  $W \propto H^H(HH^H + K\sigma^2/P\,I)^{-1}$.

## Verification

95 tests (99 % line coverage) cover the properties that would otherwise fail silently:

* Uncoded QPSK and 16-QAM error rates against theory; the noise-variance and LLR conventions;
  Gray neighbours differing in exactly one bit.
* Polar reliabilities against exact erasure probabilities from enumerating all erasure patterns; the
  batched decoder against a plain recursive SC decoder; the correct bit-channel ordering against the
  bit-reversed one.
* LDPC: no empty rows or columns, no 4-cycles, full rank, $GH^T = 0$, linearity, batched decoding
  equal to block-by-block decoding.
* MIMO: power constraint, ZF diagonalisation, the SINR formula, regulariser optimality of RZF,
  main-lobe width against array theory.
* Seeded determinism and regression anchors for the end-to-end BER numbers.

CI runs the linter, the tests on Python 3.10 to 3.13, and a quick run of every figure script.

## Scope and limitations

* Plain SC decoding without CRC and without list decoding, so the polar code does not reach the
  performance of the code standardised for 5G NR (3GPP TS 38.212).
* The LDPC code is a random PEG construction, not the quasi-cyclic base graphs of 5G NR. There is
  no rate matching and no HARQ.
* The coded link is AWGN only. The MIMO link is i.i.d. flat Rayleigh fading with perfect channel
  knowledge: no channel estimation, pilot contamination, frequency selectivity, OFDM or
  synchronisation. Absolute numbers should be read as idealised.
* Results are Monte-Carlo estimates; the figure states how many error events back each point.

## What changed in v0.2

The first version (v0.1) looked plausible but several results could not be trusted. The rewrite
fixed the following and added a regression test for each:

| Area | v0.1 behaviour | Effect |
|---|---|---|
| Polar | bit-channels ranked in bit-reversed order | 36 of 128 information positions wrong at N = 256, K = 128 |
| LDPC | every column had weight 1; 83 of 128 check rows were empty; GF(2) rank 45 of 128 | most parity bits were unconstrained, so little real coding gain |
| LLR | demodulator was given $N_0/2$ instead of $N_0$ | LLRs 2× too large (harmless for min-sum, wrong for any decoder that uses magnitudes) |
| MIMO | regulariser $N_t/\mathrm{SNR}$ instead of $K\sigma^2/P$; square 64 × 64 single-user link | "MMSE" curve was not MMSE; not a multi-user massive-MIMO setting |
| Docs | described as "high-fidelity" and "extreme" 3GPP building blocks; listed LDPC(64,32) while the code ran (256,128) | claims not supported by the code; replaced by the scope above |

The decoders also moved from per-block Python loops to batched NumPy; the LDPC decoder now takes a
fraction of a millisecond per block.

## Repository layout

```
src/phy_sim/      library (modulation, channel, polar_code, ldpc_code, mimo, simulator)
tests/            pytest suite
scripts/          figure and table scripts (all accept --quick and --results-dir)
results/          generated figures and CSV files
.github/          CI and Dependabot configuration
```

## Author

Islam Emad Ismail, Electronics and Communications Engineering, Horus University Egypt (B.Sc. 2026).
[Portfolio](https://islam-8.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/islam-ismail-18a88b381) ·
[ORCID 0009-0002-2829-4912](https://orcid.org/0009-0002-2829-4912)

Released under the [MIT License](LICENSE).
