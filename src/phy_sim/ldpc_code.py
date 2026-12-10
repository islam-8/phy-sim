"""LDPC codes: PEG construction, systematic GF(2) encoder and a batched min-sum decoder.

Construction
    The parity-check matrix ``H`` (``M x N``, ``M = N - K``) has a fixed column weight and is
    built with the progressive-edge-growth (PEG) algorithm of Hu, Eleftheriou and Arnold, which
    places every edge so that it closes the largest possible cycle. Check degrees stay balanced
    because ties are always broken towards the check with the lowest current degree.

Encoding
    Gauss-Jordan elimination over GF(2) (pivots taken from the right-most columns) yields
    ``M`` parity positions that are determined by the other ``K`` positions. The columns of ``H``
    are permuted so that the code is systematic, ``x = [message | parity]``; the permuted ``H``
    stays sparse and describes the same code up to relabelling of the coordinates.

Decoding
    Normalised min-sum belief propagation with a flooding schedule, vectorised over a batch of
    codewords. Decoding stops as soon as every codeword in the batch has a zero syndrome.

This is a random PEG code, not the quasi-cyclic base-graph code standardised for 5G NR
(3GPP TS 38.212).
"""

from __future__ import annotations

import numpy as np


def _peg_parity_check(
    n_vars: int, n_checks: int, col_weight: int, rng: np.random.Generator
) -> np.ndarray:
    """Progressive-edge-growth parity-check matrix with constant column weight."""
    var_adj: list[list[int]] = [[] for _ in range(n_vars)]
    chk_adj: list[list[int]] = [[] for _ in range(n_checks)]
    chk_deg = np.zeros(n_checks, dtype=int)

    def lowest_degree(candidates) -> int:
        pool = np.fromiter(candidates, dtype=int)
        best = pool[chk_deg[pool] == chk_deg[pool].min()]
        return int(rng.choice(best))

    for v in range(n_vars):
        for k in range(col_weight):
            if k == 0:
                candidates = range(n_checks)
            else:
                # Grow a breadth-first tree from v. Checks it cannot reach close no cycle; if
                # the tree covers every check, take the checks of its deepest layer instead.
                reached = set(var_adj[v])
                layer = set(var_adj[v])
                seen = {v}
                while True:
                    fresh_vars = {u for c in layer for u in chk_adj[c]} - seen
                    seen |= fresh_vars
                    fresh_checks = {c for u in fresh_vars for c in var_adj[u]} - reached
                    if not fresh_checks:
                        candidates = set(range(n_checks)) - reached
                        break
                    reached |= fresh_checks
                    if len(reached) == n_checks:
                        candidates = fresh_checks
                        break
                    layer = fresh_checks
                if not candidates:
                    candidates = set(range(n_checks)) - set(var_adj[v])
                    if not candidates:
                        raise ValueError("column weight exceeds the number of checks")
            c = lowest_degree(candidates)
            var_adj[v].append(c)
            chk_adj[c].append(v)
            chk_deg[c] += 1

    H = np.zeros((n_checks, n_vars), dtype=np.uint8)
    for v, checks in enumerate(var_adj):
        H[checks, v] = 1
    return H


def _systematic_form(H: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Split ``H`` into information and parity columns.

    Returns ``(perm, A)`` such that, for the column order ``perm = [info | parity]``, a codeword
    is ``[u | A u mod 2]``; or ``None`` if ``H`` does not have full row rank.
    """
    n_checks, n_vars = H.shape
    work = H.astype(np.uint8)
    pivot_cols: list[int] = []
    row = 0
    for col in range(n_vars - 1, -1, -1):
        if row == n_checks:
            break
        candidates = np.flatnonzero(work[row:, col])
        if candidates.size == 0:
            continue
        pivot = row + int(candidates[0])
        if pivot != row:
            work[[row, pivot]] = work[[pivot, row]]
        eliminate = work[:, col].astype(bool)
        eliminate[row] = False
        work[eliminate] ^= work[row]
        pivot_cols.append(col)
        row += 1
    if row < n_checks:
        return None
    parity_cols = np.array(pivot_cols)
    info_cols = np.setdiff1d(np.arange(n_vars), parity_cols)
    return np.concatenate([info_cols, parity_cols]), work[:, info_cols]


class LDPCCode:
    """Systematic ``(N, K)`` LDPC code with a PEG parity-check matrix."""

    def __init__(
        self, N: int, K: int, col_weight: int = 3, seed: int = 0, max_attempts: int = 50
    ) -> None:
        if not 0 < K < N:
            raise ValueError("need 0 < K < N")
        self.N, self.K, self.M = N, K, N - K
        for attempt in range(max_attempts):
            rng = np.random.default_rng(seed + attempt)
            H = _peg_parity_check(N, self.M, col_weight, rng)
            form = _systematic_form(H)
            if form is not None:
                break
        else:
            raise RuntimeError("could not build a full-rank parity-check matrix")
        perm, parity_map = form
        self.rate = K / N
        self.H = H[:, perm]  # sparse, columns ordered [message | parity]
        self.parity_map = parity_map  # (M, K): parity = parity_map @ message (mod 2)
        self._parity_map_t = parity_map.T.astype(np.int32)
        self._build_graph_tables()

    # -------------------------------------------------------------------- encoding
    @property
    def G(self) -> np.ndarray:
        """Systematic generator matrix ``[I_K | A^T]`` (``K x N``)."""
        return np.concatenate([np.eye(self.K, dtype=np.uint8), self.parity_map.T], axis=1)

    def encode(self, message: np.ndarray) -> np.ndarray:
        """Encode ``(..., K)`` message bits into ``(..., N)`` code bits ``[message | parity]``."""
        message = np.asarray(message, dtype=np.uint8)
        if message.shape[-1] != self.K:
            raise ValueError(f"expected {self.K} message bits, got {message.shape[-1]}")
        parity = (message.astype(np.int32) @ self._parity_map_t) & 1
        return np.concatenate([message, parity.astype(np.uint8)], axis=-1)

    def syndrome(self, bits: np.ndarray) -> np.ndarray:
        """``H x^T mod 2`` for ``(..., N)`` bits; all zeros for a valid codeword."""
        return (np.asarray(bits, dtype=np.int32) @ self.H.T.astype(np.int32)) & 1

    # -------------------------------------------------------------------- decoding
    def _build_graph_tables(self) -> None:
        rows, cols = np.nonzero(self.H)  # row-major: edges are grouped by check
        n_edges = rows.size
        check_deg = np.bincount(rows, minlength=self.M)
        var_deg = np.bincount(cols, minlength=self.N)

        # Padded index tables; the padding entry points at a dummy slot (edge n_edges / var N).
        check_edges = np.full((self.M, check_deg.max()), n_edges, dtype=np.intp)
        check_vars = np.full((self.M, check_deg.max()), self.N, dtype=np.intp)
        start = np.concatenate([[0], np.cumsum(check_deg)])
        for r in range(self.M):
            edges = np.arange(start[r], start[r + 1])
            check_edges[r, : edges.size] = edges
            check_vars[r, : edges.size] = cols[edges]

        by_var = np.argsort(cols, kind="stable")
        var_start = np.concatenate([[0], np.cumsum(var_deg)])
        var_edges = np.full((self.N, var_deg.max()), n_edges, dtype=np.intp)
        for c in range(self.N):
            edges = by_var[var_start[c] : var_start[c + 1]]
            var_edges[c, : edges.size] = edges

        self._n_edges = n_edges
        self._edge_var = cols
        self._check_edges = check_edges
        self._check_vars = check_vars
        self._var_edges = var_edges

    def _syndrome_is_zero(self, hard: np.ndarray) -> np.ndarray:
        padded = np.concatenate([hard, np.zeros((hard.shape[0], 1), dtype=np.uint8)], axis=1)
        parity = padded[:, self._check_vars].sum(axis=2, dtype=np.int32) & 1
        return ~parity.any(axis=1)

    def decode_codeword(
        self, llr: np.ndarray, max_iter: int = 50, alpha: float = 0.8
    ) -> np.ndarray:
        """Normalised min-sum decoding of ``(..., N)`` LLRs into hard-decision code bits.

        ``alpha`` scales the check-node messages (0.75-0.85 works well for min-sum).
        """
        llr = np.asarray(llr, dtype=float)
        if llr.shape[-1] != self.N:
            raise ValueError(f"expected {self.N} LLRs, got {llr.shape[-1]}")
        lead = llr.shape[:-1]
        llr = llr.reshape(-1, self.N)
        n_edges = self._n_edges
        big = 1e30  # magnitude of the padding entries: never the minimum of a real check

        hard = (llr < 0).astype(np.uint8)
        result = hard.copy()
        slots = np.arange(self._check_edges.shape[1])

        # Only blocks whose syndrome is still non-zero keep iterating: finished blocks are
        # dropped from the working arrays, so the cost follows the number of hard blocks.
        active = np.flatnonzero(~self._syndrome_is_zero(hard))
        llr = llr[active]
        var_to_check = np.empty((active.size, n_edges + 1))
        var_to_check[:, :n_edges] = llr[:, self._edge_var]
        check_to_var = np.zeros_like(var_to_check)

        for _ in range(max_iter):
            if active.size == 0:
                break
            var_to_check[:, n_edges] = big
            msgs = var_to_check[:, self._check_edges]  # (batch, M, max check degree)
            negative = msgs < 0
            mags = np.abs(msgs)
            first = mags.argmin(axis=2)[..., None]
            min1 = np.take_along_axis(mags, first, axis=2)
            min2 = np.where(slots == first, np.inf, mags).min(axis=2, keepdims=True)
            odd = negative.sum(axis=2, keepdims=True) & 1
            sign = np.where((odd ^ negative) == 1, -1.0, 1.0)  # product of the *other* signs
            magnitude = np.where(slots == first, min2, min1)
            check_to_var[:, self._check_edges] = alpha * sign * magnitude
            check_to_var[:, n_edges] = 0.0

            total = llr + check_to_var[:, self._var_edges].sum(axis=2)
            var_to_check[:, :n_edges] = total[:, self._edge_var] - check_to_var[:, :n_edges]

            hard = (total < 0).astype(np.uint8)
            result[active] = hard
            finished = self._syndrome_is_zero(hard)
            if finished.any():
                keep = ~finished
                active, llr = active[keep], llr[keep]
                var_to_check, check_to_var = var_to_check[keep], check_to_var[keep]
        return result.reshape(*lead, self.N)

    def decode(self, llr: np.ndarray, max_iter: int = 50, alpha: float = 0.8) -> np.ndarray:
        """Decode ``(..., N)`` LLRs and return the ``(..., K)`` message bits."""
        return self.decode_codeword(llr, max_iter, alpha)[..., : self.K]
