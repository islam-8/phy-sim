# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-07

A rewrite that fixes results which could not be trusted in 0.1.0. See "What changed in v0.2" in
the README for the evidence behind each item.

### Fixed
- Polar: bit-channels were ranked in bit-reversed order, so 36 of 128 information positions were
  wrong at N = 256, K = 128.
- LDPC: the parity-check matrix was degenerate (column weight 1, 83 of 128 check rows empty, GF(2)
  rank 45 of 128). It is now built with progressive edge growth (column weight 3, full rank).
- QAM: the LLR scale used $N_0/2$ instead of $N_0$; `noise_var` is now always the total complex
  noise variance.
- MIMO: the regulariser of the "MMSE" precoder was mis-scaled, and the experiment was a square
  64 x 64 single-user link. It is now a multi-user downlink (64 antennas, 8 users).

### Added
- Batched decoders (polar SC with rate-0/rate-1 shortcuts, LDPC normalised min-sum with active-block
  compaction), a seeded Monte-Carlo simulator with a block-error stopping rule, and
  MRT / ZF / RZF precoding with sum-rate and ULA beamforming helpers.
- 95 tests, GitHub Actions CI (lint, tests on Python 3.10 to 3.13, figure-script smoke run),
  Dependabot, MIT licence, `pyproject.toml` packaging and reproducible figure and table scripts.

### Changed
- The package is now `phy_sim` under `src/` and installable with `pip install -e .`.
- Documentation no longer claims standards compliance; scope and limitations are stated.

## [0.1.0]

Initial prototype.
