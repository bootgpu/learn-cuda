import ctypes

import torch

from bootgpu.problem import ProblemBase


class Problem(ProblemBase):
    # Each element sums up to `inner` products of values in [-1, 1], in a different order than cuBLAS.
    atol = 1e-3
    rtol = 1e-4

    def reference(self, M, N, P, rows, cols, inner):
        torch.mm(M, N, out=P)

    def signature(self):
        return {
            "M": (ctypes.c_void_p, "in"),
            "N": (ctypes.c_void_p, "in"),
            "P": (ctypes.c_void_p, "out"),
            "rows": (ctypes.c_int, "in"),
            "cols": (ctypes.c_int, "in"),
            "inner": (ctypes.c_int, "in"),
        }

    def _case(self, m, n):
        M = torch.as_tensor(m, dtype=torch.float32).to(self.device)
        N = torch.as_tensor(n, dtype=torch.float32).to(self.device)
        rows, inner = M.shape
        cols = N.shape[1]
        P = torch.empty(rows, cols, device=self.device)
        return {"M": M, "N": N, "P": P, "rows": rows, "cols": cols, "inner": inner}

    def _random(self, rows, inner, cols):
        return self._case(torch.empty(rows, inner).uniform_(-1, 1), torch.empty(inner, cols).uniform_(-1, 1))

    def examples(self):
        return [
            self._case(
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 2.0], [1.0, 1.0, -1.0, 1.0]],
            ),
            self._case([[2.0, -1.0]], [[1.0, 0.5, 3.0], [4.0, 2.0, -1.0]]),
        ]

    # rows, inner and cols differ in every case but 1x1x1, and none of the larger ones is a multiple of 16:
    # mixing up the three sizes, skipping the zero fill at the edges or returning early fails here. A missing
    # first barrier fails the 20x37x18 case; a missing second barrier is not caught (the next phase's global
    # loads take longer than the slower warps need to finish the current tile). A kernel that never uses
    # shared memory passes too: only P is checked.
    def tests(self):
        return [
            self._case([[3.0]], [[-2.0]]),
            # Smaller than one tile in every direction.
            self._random(5, 7, 3),
            # More than one block both ways, and a last phase that is only partly full.
            self._random(20, 37, 18),
            # A dot product of length 1.
            self._random(40, 1, 30),
            # Tall and wide.
            self._random(300, 20, 8),
            self._random(8, 20, 300),
            self._random(90, 100, 90),
            # The longest dot product: 125 phases.
            self._random(4, 2000, 4),
        ]
