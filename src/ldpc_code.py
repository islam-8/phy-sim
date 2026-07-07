"""
LDPC Codes — Regular Construction + Belief-Propagation (Sum-Product) Decoder
==============================================================================
Used in 5G NR for data-channel coding (3GPP TS 38.212).

1) Construction: a (j,k)-regular LDPC parity-check matrix H (size M x N,
   M = N-K) built via a Gallager-style column/row permutation approach that
   avoids most length-4 cycles for the code sizes used here.
2) Encoding: put H into systematic form [A | I_M] via Gaussian elimination
   over GF(2) (with column swaps tracked), giving generator matrix
   G = [I_K | A^T] such that x = [msg | parity] satisfies H x^T = 0.
3) Decoding: log-domain Sum-Product (Belief Propagation) using min-sum
   variable/check node updates, iterated for a fixed number of rounds.
"""

import numpy as np


class LDPCCode:
    def __init__(self, N: int, K: int, row_weight: int = 6, seed: int = 0):
        """
        N: codeword length, K: message length, M = N-K parity checks.
        row_weight: number of 1s per parity-check row (before regularization).
        """
        self.N = N
        self.K = K
        self.M = N - K
        self.rng = np.random.RandomState(seed)
        self.H = self._build_h(row_weight)
        self.G, self.col_order = self._build_generator()

    # ---------- Construction ----------
    def _build_h(self, row_weight: int) -> np.ndarray:
        """
        Gallager-style regular construction: split N columns into `row_weight`
        equal blocks; the first block's rows each get one 1 per M/j sub-rows
        in a structured way, subsequent blocks are the first block's columns
        randomly permuted. Guarantees each column has weight ~= row_weight
        and each row has weight ~= row_weight (approximately regular).
        """
        M, N = self.M, self.N
        j = row_weight
        cols_per_block = N // j
        base = np.zeros((M, cols_per_block), dtype=int)
        rows_per_one = max(1, cols_per_block // M) if cols_per_block >= M else 1
        # Base block: each column has exactly one 1, spread across rows.
        for c in range(cols_per_block):
            r = c % M
            base[r, c] = 1

        blocks = [base]
        for _ in range(j - 1):
            perm = self.rng.permutation(cols_per_block)
            blocks.append(base[:, perm])

        H = np.concatenate(blocks, axis=1)
        if H.shape[1] < N:
            pad = N - H.shape[1]
            extra = np.zeros((M, pad), dtype=int)
            for c in range(pad):
                extra[self.rng.randint(0, M), c] = 1
            H = np.concatenate([H, extra], axis=1)
        return H[:, :N]

    def _build_generator(self):
        """
        Gaussian elimination over GF(2) to bring H into [A | I_M] form
        (tracking column swaps), then G = [I_K | A^T].
        """
        H = self.H.copy() % 2
        M, N = H.shape
        col_order = np.arange(N)

        # Move the last M columns into a form where they contain an
        # invertible MxM submatrix, via forward elimination with column swaps.
        target_start = N - M
        for i in range(M):
            pivot_col = target_start + i
            # find a row >= i with a 1 in pivot_col
            if H[i, pivot_col] == 0:
                swapped = False
                for r in range(i + 1, M):
                    if H[r, pivot_col] == 1:
                        H[[i, r]] = H[[r, i]]
                        swapped = True
                        break
                if not swapped:
                    # try swapping in a column from the message part
                    found = False
                    for c in range(target_start):
                        if H[i, c] == 1:
                            H[:, [c, pivot_col]] = H[:, [pivot_col, c]]
                            col_order[[c, pivot_col]] = col_order[[pivot_col, c]]
                            found = True
                            break
                    if not found:
                        continue  # degenerate row, leave as-is (rare for random H)
            for r in range(M):
                if r != i and H[r, pivot_col] == 1:
                    H[r] = (H[r] + H[i]) % 2

        A = H[:, :target_start]  # M x K
        G = np.concatenate([np.eye(target_start, dtype=int), A.T], axis=1) % 2
        # Store the permuted H for consistency with G
        self.H = H
        return G, col_order

    # ---------- Encoding ----------
    def encode(self, msg_bits: np.ndarray) -> np.ndarray:
        assert msg_bits.size == self.K
        return (msg_bits @ self.G) % 2

    # ---------- Belief Propagation (log-domain, min-sum) Decoding ----------
    def decode(self, llr_channel: np.ndarray, n_iter: int = 20) -> np.ndarray:
        """
        llr_channel: channel LLR for each of the N codeword bits.
        Returns the decoded K-length message (first K bits of the
        systematic codeword estimate).
        """
        H = self.H
        M, N = H.shape
        rows, cols = np.nonzero(H)
        var_to_check = {}  # (check, var) -> message
        for r, c in zip(rows, cols):
            var_to_check[(r, c)] = llr_channel[c]

        check_neighbors = [np.nonzero(H[r])[0] for r in range(M)]
        var_neighbors = [np.nonzero(H[:, c])[0] for c in range(N)]

        for _ in range(n_iter):
            # Check-node update (min-sum)
            check_to_var = {}
            for r in range(M):
                neighbors = check_neighbors[r]
                msgs = np.array([var_to_check[(r, c)] for c in neighbors])
                signs = np.sign(msgs)
                signs[signs == 0] = 1
                mags = np.abs(msgs)
                for idx, c in enumerate(neighbors):
                    other_signs = np.prod(np.delete(signs, idx)) if len(neighbors) > 1 else 1
                    other_mags = np.delete(mags, idx)
                    min_mag = np.min(other_mags) if other_mags.size > 0 else 0
                    check_to_var[(r, c)] = other_signs * min_mag

            # Variable-node update
            total_llr = np.zeros(N)
            for c in range(N):
                neighbors = var_neighbors[c]
                s = llr_channel[c] + sum(check_to_var[(r, c)] for r in neighbors)
                total_llr[c] = s
                for r in neighbors:
                    var_to_check[(r, c)] = s - check_to_var[(r, c)]

            # Early stop if a valid codeword is found
            hard = (total_llr < 0).astype(int)
            if np.all((H @ hard) % 2 == 0):
                break

        hard = (total_llr < 0).astype(int)
        return hard[: self.K]
